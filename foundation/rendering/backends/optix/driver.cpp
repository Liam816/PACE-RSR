// CUDA driver API and OptiX host implementation. All GPU objects are private
// to a render session. The caller owns geometry arrays, including skin data.
#include <cuda.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <optix_stack_size.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "abi.h"

#if OPTIX_VERSION < 80000
#error "Use OptiX SDK 8.x or 9.0 with the corresponding NVIDIA driver"
#endif

namespace {
using Error = std::runtime_error;
static void check(CUresult code, const char* operation) {
    if (code == CUDA_SUCCESS) return;
    const char* details = nullptr;
    cuGetErrorString(code, &details);
    throw Error(std::string(operation) + ": " + (details ? details : std::to_string(code)));
}
static void check(OptixResult code, const char* operation, const char* log = "") {
    if (code != OPTIX_SUCCESS)
        throw Error(std::string(operation) + ": OptiX error " + std::to_string(code) + " " + log);
}
#define TRY(expr) check((expr), #expr)

class Primary {
public:
    CUdevice device;
    CUcontext context;
    explicit Primary(int ordinal) {
        TRY(cuInit(0));
        TRY(cuDeviceGet(&device, ordinal));
        int major, minor;
        TRY(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device));
        TRY(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device));
        if (10 * major + minor < 75) throw Error("PSR OptiX requires compute capability 7.5+");
        TRY(cuDevicePrimaryCtxRetain(&context, device));
    }
    ~Primary() { cuDevicePrimaryCtxRelease(device); }
};
class Current {
public:
    explicit Current(CUcontext ctx) { TRY(cuCtxPushCurrent(ctx)); }
    ~Current() { CUcontext prev; cuCtxPopCurrent(&prev); }
};
struct Buffer {
    CUdeviceptr ptr = 0;
    size_t size = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() { if (ptr) cuMemFree(ptr); }
    void reserve(size_t bytes) {
        if (bytes <= size) return;
        if (ptr) TRY(cuMemFree(ptr));
        ptr = size = 0;
        TRY(cuMemAlloc(&ptr, bytes));
        size = bytes;
    }
    template<class T> T* allocate(size_t count) {
        reserve(count * sizeof(T));
        return reinterpret_cast<T*>(ptr);
    }
    template<class T> T* upload(const void* data, size_t count) {
        if (!data) return nullptr;
        auto* dst = allocate<T>(count);
        TRY(cuMemcpyHtoD(ptr, data, sizeof(T) * count));
        return dst;
    }
    // A null source is permitted only for a previously uploaded, read-only
    // calibration buffer retained by the same camera.
    template<class T> T* calibration(const void* data, size_t count) {
        if (data) return upload<T>(data, count);
        if (!ptr || count * sizeof(T) > size) throw Error("Missing camera calibration");
        return reinterpret_cast<T*>(ptr);
    }
    template<class T> void download(void* dest, size_t count) const {
        TRY(cuMemcpyDtoH(dest, ptr, sizeof(T) * count));
    }
};

struct Accel {
    Buffer data;
    OptixTraversableHandle handle = 0;
    void build(OptixDeviceContext ctx, CUstream stream, Buffer& scratch,
               const OptixBuildInput& input, bool dynamic) {
        OptixAccelBuildOptions options{};
        bool update = dynamic && handle;
        options.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE |
                             (dynamic ? OPTIX_BUILD_FLAG_ALLOW_UPDATE : 0);
        options.operation = update ? OPTIX_BUILD_OPERATION_UPDATE : OPTIX_BUILD_OPERATION_BUILD;
        OptixAccelBufferSizes sizes{};
        TRY(optixAccelComputeMemoryUsage(ctx, &options, &input, 1, &sizes));
        if (update && sizes.outputSizeInBytes > data.size)
            throw Error("OptiX update requires a larger acceleration structure");
        data.reserve(sizes.outputSizeInBytes);
        scratch.reserve(std::max(sizes.tempSizeInBytes, sizes.tempUpdateSizeInBytes));
        TRY(optixAccelBuild(ctx, stream, &options, &input, 1, scratch.ptr, scratch.size,
                            data.ptr, data.size, &handle, nullptr, 0));
    }
};

struct Part {
    Buffer vertices, normals, uv, faces, nidx, uidx, textures[3];
    Accel gas;
    int kind, nverts, nnorms, nfaces;
    const void *skinVertices, *skinNormals;
    bool dirty = false;

    // Independent OBJ index arrays and textures can have different lengths.
    void init(Mesh& m, void* const* a, const int* sizes) {
        nverts = sizes[0];
        nnorms = sizes[1];
        nfaces = sizes[3];
        int width = sizes[4], height = sizes[5];
        kind = sizes[6];
        skinVertices = a[0]; skinNormals = a[1];
        m.pos = vertices.upload<P>(a[0], nverts);
        m.norm = normals.upload<P>(a[1], nnorms);
        m.uv = uv.upload<P>(a[2], sizes[2]);
        m.ids = faces.upload<Face>(a[3], nfaces);
        m.nidx = nidx.upload<Face>(a[4], nfaces);
        m.uidx = uidx.upload<Face>(a[5], nfaces);
        const float* mat = static_cast<const float*>(a[6]);
        m.albedo = {mat[0], mat[1], mat[2]};
        m.metal = mat[3]; m.rough = mat[4]; m.tag = int(mat[5]);
        Map* maps[] = {&m.rgb, &m.orm, &m.normalMap};
        for (int i = 0; i < 3; ++i)
            *maps[i] = {textures[i].upload<uint8_t>(a[7+i], size_t(width)*height*3), width, height};
    }
    void build(OptixDeviceContext ctx, CUstream stream, Buffer& scratch) {
        if (dirty) {
            vertices.upload<P>(skinVertices, nverts);
            normals.upload<P>(skinNormals, nnorms);
        }
        OptixBuildInput in{};
        in.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        auto& tri = in.triangleArray;
        tri.vertexBuffers = &vertices.ptr;
        tri.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
        tri.numVertices = nverts;
        tri.vertexStrideInBytes = sizeof(P);
        tri.indexBuffer = faces.ptr;
        tri.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
        tri.numIndexTriplets = nfaces;
        tri.indexStrideInBytes = sizeof(Face);
        unsigned flags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
        tri.flags = &flags;
        tri.numSbtRecords = 1;
        gas.build(ctx, stream, scratch, in, kind < 0);
        dirty = false;
    }
};

struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Record {
    char header[OPTIX_SBT_RECORD_HEADER_SIZE];
};

struct Renderer {
    CUstream stream = nullptr;
    OptixDeviceContext ctx = nullptr;
    OptixModule module = nullptr;
    OptixProgramGroup groups[3]{};
    OptixPipeline pipeline = nullptr;
    OptixShaderBindingTable sbt{};
    Buffer records, hdr, launchParams, meshes, instances, scratch;
    Buffer dirs, sub, dist, ids, active, materials, surface, plate, image, delta, shadow;
    Buffer ratio, tmp, guide, out;
    Params p{};
    std::vector<std::unique_ptr<Part>> parts;
    std::vector<Mesh> desc;
    std::vector<OptixInstance> objects;
    Accel ias;
    bool posed = false;
    bool ranged = false;

    void init(CUcontext current, const char* ptx, size_t bytes) {
        static const OptixResult result = optixInit();
        check(result, "optixInit, check libnvoptix and the installed driver");
        TRY(cuStreamCreate(&stream, CU_STREAM_DEFAULT));
        OptixDeviceContextOptions contextOptions{};
        TRY(optixDeviceContextCreate(current, &contextOptions, &ctx));
        OptixModuleCompileOptions mo{};
        OptixPipelineCompileOptions po{};
        po.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
        po.numPayloadValues = 5;
        po.numAttributeValues = 2;
        po.pipelineLaunchParamsVariableName = "psr";
        po.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
        char log[8192]{};
        size_t logSize = sizeof(log);
        check(optixModuleCreate(ctx, &mo, &po, ptx, bytes, log, &logSize, &module),
              "optixModuleCreate", log);
        OptixProgramGroupDesc pg[3]{};
        pg[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
        pg[0].raygen.module = module;
        pg[0].raygen.entryFunctionName = "__raygen__main";
        pg[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
        pg[1].miss.module = module;
        pg[1].miss.entryFunctionName = "__miss__empty";
        pg[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
        pg[2].hitgroup.moduleCH = module;
        pg[2].hitgroup.entryFunctionNameCH = "__closesthit__mesh";
        OptixProgramGroupOptions go{};
        logSize = sizeof(log);
        check(optixProgramGroupCreate(ctx, pg, 3, &go, log, &logSize, groups),
              "optixProgramGroupCreate", log);
        OptixPipelineLinkOptions lo{};
        lo.maxTraceDepth = 1;
        logSize = sizeof(log);
        check(optixPipelineCreate(ctx, &po, &lo, groups, 3, log, &logSize, &pipeline),
              "optixPipelineCreate", log);
        OptixStackSizes stack{};
        Record headers[3]{};
        for (int i = 0; i < 3; ++i) {
            TRY(optixUtilAccumulateStackSizes(groups[i], &stack, pipeline));
            TRY(optixSbtRecordPackHeader(groups[i], &headers[i]));
        }
        unsigned dcTraversal, dcState, continuation;
        TRY(optixUtilComputeStackSizes(&stack, 1, 0, 0, &dcTraversal, &dcState, &continuation));
        TRY(optixPipelineSetStackSize(pipeline, dcTraversal, dcState, continuation, 2));
        records.upload<Record>(headers, 3);
        sbt.raygenRecord = records.ptr;
        sbt.missRecordBase = records.ptr + sizeof(Record);
        sbt.hitgroupRecordBase = records.ptr + 2*sizeof(Record);
        sbt.missRecordStrideInBytes = sbt.hitgroupRecordStrideInBytes = sizeof(Record);
        sbt.missRecordCount = sbt.hitgroupRecordCount = 1;
    }
    ~Renderer() {
        if (stream) cuStreamSynchronize(stream);
        if (pipeline) optixPipelineDestroy(pipeline);
        for (auto g : groups) if (g) optixProgramGroupDestroy(g);
        if (module) optixModuleDestroy(module);
        if (ctx) optixDeviceContextDestroy(ctx);
        if (stream) cuStreamDestroy(stream);
    }

    void add(void* const* arrays, const int* sizes) {
        if (posed) throw Error("Geometry cannot be appended after rendering");
        parts.emplace_back(std::make_unique<Part>());
        desc.emplace_back();
        parts.back()->init(desc.back(), arrays, sizes);
        parts.back()->build(ctx, stream, scratch);
    }
    void sync(const float* poses) {
        bool changed = !posed;
        objects.resize(parts.size());
        for (size_t i = 0; i < parts.size(); ++i) {
            auto& obj = objects[i];
            auto& part = *parts[i];
            const float identity[] = {1,0,0,0,0,1,0,0,0,0,1,0};
            const float* transform = part.kind == 0 ? poses+12*i : identity;
            if (part.dirty) {
                part.build(ctx, stream, scratch);
                changed = true;
            }
            if (posed && obj.traversableHandle == part.gas.handle &&
                !std::memcmp(obj.transform, transform, sizeof(obj.transform))) continue;
            std::memcpy(obj.transform, transform, sizeof(obj.transform));
            for (int row=0; row<3; ++row)
                std::memcpy(&desc[i].axes[row], transform+4*row, sizeof(P));
            obj.instanceId = i;
            obj.visibilityMask = part.kind > 0 ? FIXED : MOVING;
            obj.traversableHandle = part.gas.handle;
            changed = true;
        }
        if (changed && !objects.empty()) {
            p.parts = meshes.upload<Mesh>(desc.data(), desc.size());
            instances.upload<OptixInstance>(objects.data(), objects.size());
            OptixBuildInput in{};
            in.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
            in.instanceArray.instances = instances.ptr;
            in.instanceArray.numInstances = objects.size();
            ias.build(ctx, stream, scratch, in, true);
            p.world = ias.handle;
        }
        posed = true;
    }

    void launch(Pass pass) {
        p.pass = pass;
        launchParams.upload<Params>(&p, 1);
        TRY(optixLaunch(pipeline, stream, launchParams.ptr, sizeof(Params),
                        &sbt, p.width, p.height, 1));
        TRY(cuStreamSynchronize(stream));
    }

    void depth(void* const* a, int w, int h) {
        ranged = false;
        sync(static_cast<float*>(a[0]));
        p.width = w; p.height = h;
        const size_t n = size_t(w)*h;
        p.eye = *static_cast<P*>(a[1]);
        p.dirs = dirs.calibration<P>(a[2], n);
        p.dist = dist.allocate<float>(n);
        p.ids = ids.allocate<int>(n);
        launch(RANGE);
        dist.download<float>(a[3], n);
        ids.download<int>(a[4], n);
        ranged = true;
    }
    void shade(void* const* a) {
        if (!PSR_SCENE_MATERIALS) throw Error("Scene shader extension missing, rebuild with a material directory");
        if (!ranged) throw Error("Shading requires a depth pass");
        const size_t n = size_t(p.width)*p.height;
        p.eye = *static_cast<P*>(a[0]);
        p.dirs = dirs.calibration<P>(a[1], n);
        p.sub = sub.calibration<P>(a[2], 4*n);
        p.active = active.upload<uint8_t>(a[3], n);
        p.materials = materials.upload<int>(a[4], desc.size());
        p.frame = *static_cast<Frame*>(a[5]);
        p.surface = surface.calibration<Surface>(a[6], n);
        p.plate = plate.calibration<P>(a[7], n);
        p.image = image.allocate<Pixel>(n);
        p.delta = delta.allocate<P>(n);
        p.shadow = shadow.allocate<float>(n);
        p.scanned = a[11] != nullptr;
        if (p.scanned) p.half = *static_cast<P*>(a[11]);
        launch(SHADE);
        image.download<Pixel>(a[8], n);
        delta.download<P>(a[9], n);
        shadow.download<float>(a[10], n);
    }
    void paint(void* const* a, int w, int h, float focal, int spp, int rays, int wrist) {
        ranged = false;
        sync(static_cast<float*>(a[0]));
        p.width = w; p.height = h;
        const size_t n = size_t(w)*h;
        std::memcpy(p.cam, a[1], sizeof(p.cam));
        p.focal = focal; p.spp = spp; p.rays = rays;
        p.wrist = wrist != 0;
        p.dirs = dirs.upload<P>(a[2], n*spp);
        p.guide = guide.allocate<P>(n);
        p.ratio = ratio.allocate<P>(n);
        p.tmp = tmp.allocate<P>(n);
        p.out = out.allocate<uint8_t>(3*n);
        launch(PREVIEW);
        launch(HORIZONTAL);
        launch(VERTICAL);
        out.download<uint8_t>(a[3], 3*n);
    }
};

// Every call restores the caller's CUDA context. NumPy owns input memory,
// and all commands using those buffers finish before returning to Python.
struct Session {
    Primary gpu;
    std::unique_ptr<Renderer> renderer;
    Session(int device, const char* ptx, size_t bytes) : gpu(device) {
        Current current(gpu.context);
        auto value = std::make_unique<Renderer>();
        value->init(gpu.context, ptx, bytes);
        renderer = std::move(value);
    }
};
thread_local std::string last_error;
template<class F> int guard(F fn) noexcept {
    try {
        fn();
        return 0;
    } catch (const std::exception& e) {
        last_error = e.what();
        return 1;
    } catch (...) {
        last_error = "Unknown exception in OptiX backend";
        return 1;
    }
}
template<class F> int run(Session* s, F fn) noexcept {
    return guard([&]{
        if (!s || !s->renderer) throw Error("OptiX session is closed");
        Current current(s->gpu.context);
        fn(*s->renderer);
    });
}
} // namespace

extern "C" {
const char* psr_program_hash() { return PSR_PTX_SHA256; }
const char* psr_error() { return last_error.c_str(); }
int psr_materials() { return PSR_SCENE_MATERIALS; }
int psr_create(int device, const char* ptx, size_t bytes, Session** out) {
    return guard([&]{ *out = new Session(device, ptx, bytes); });
}
int psr_destroy(Session* s) {
    int result = run(s, [&](Renderer&){s->renderer.reset();});
    delete s;
    return result;
}
int psr_start(Session* s, const void* hdr) {
    return run(s, [&](Renderer& r){r.p.env = r.hdr.upload<P>(hdr, 2048*1024);});
}
int psr_add(Session* s, void* const* a, const int* sizes) {
    return run(s, [&](Renderer& r){r.add(a,sizes);});
}
int psr_refit(Session* s, int i) {
    return run(s, [&](Renderer& r){
        auto& part = *r.parts.at(i);
        if (part.kind >= 0) throw Error("Only deformable geometry supports refit");
        part.dirty = true;
    });
}
int psr_depth(Session* s, void* const* a, int w, int h) {
    return run(s, [&](Renderer& r){r.depth(a,w,h);});
}
int psr_shade(Session* s, void* const* a) {
    return run(s, [&](Renderer& r){r.shade(a);});
}
int psr_paint(Session* s, void* const* a, int w, int h, float focal, int spp, int rays, int wrist) {
    return run(s, [&](Renderer& r){r.paint(a,w,h,focal,spp,rays,wrist);});
}
}
