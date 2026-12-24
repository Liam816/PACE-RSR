# FFmpeg 离线运行包

`vendor/runtime/ffmpeg-macos-arm64.tar.gz` 供本机内部使用，面向 macOS 26 及以上的 Apple Silicon 机器。FFmpeg 和 FFprobe 均为 8.0.1。打包时读取的 Mach-O 最低系统版本为 26.0。运行时使用系统框架和包内的 16 个动态库，无需安装 Homebrew。仅验证了本项目所用的本地视频读写。

解压时请保留完整的 `ffmpeg/` 目录。两个命令位于 `ffmpeg/bin/`，通过 `@loader_path/../lib/` 加载库，库之间使用 `@loader_path/`。FFmpeg 的版本输出保留上游编译配置，其中的原始编译前缀仅作来源记录。

## 来源与许可

工具取自 Homebrew 安装的 ffmpeg 8.0.1_4。包内包括 FFmpeg、dav1d、LAME、libvpx、OpenSSL、Opus、SVT-AV1、x264、x265 的随附许可与版权说明。详见解包后的 `ffmpeg/licenses/`。本构建的 `ffmpeg -L` 输出保存在 `licenses/FFmpeg-build.txt`，标明 GPL 第 3 版或更新版本。

`ffmpeg/SOURCES.json` 记录各软件包的 Homebrew 版本、上游来源、SPDX 元数据和原始二进制文件 SHA-256。字段 `licenseConcluded` 来自上游包的 Homebrew 元数据，特定 FFmpeg 构建的许可请查看上述构建说明。打包脚本修改了副本的加载路径并进行了本地签名。当前运行包不包含完整对应源码，未对外发布。如需对外分发，请先核对相关许可和源码交付要求。

## 维护者重新打包

在已安装上述版本的 Homebrew 软件、Python 3.9+ 和 Apple 命令行开发工具的机器上，从 `foundation/runtime/` 目录运行以下命令。仅维护运行包时需要此步骤。

```sh
python3 scripts/pack_ffmpeg.py
shasum -a 256 vendor/runtime/ffmpeg-macos-arm64.tar.gz
```

脚本从 PATH 查找工具，沿 `otool -L` 列出的依赖递归复制非系统库。它仅在暂存副本上修改加载指令、去掉 rpath 并进行临时签名，检查所有签名和依赖后才替换归档。改写路径时的旧签名失效警告是预期行为。可传入 `--output` 另存归档。更换运行包后同步更新主流程校验清单，并重新验证最低系统版本和视频输出。

## 独立验证

从 `foundation/runtime/` 目录执行以下命令，预期显示 H.264、320 × 240、30 帧。最后一条解码命令应正常退出且无错误输出。

```sh
work=$(mktemp -d)
tar -xzf vendor/runtime/ffmpeg-macos-arm64.tar.gz -C "$work"
cd "$work"
env -i PATH=/usr/bin:/bin /bin/sh -e <<'SH'
ffmpeg/bin/ffmpeg -version
ffmpeg/bin/ffprobe -version
ffmpeg/bin/ffmpeg -v error -f lavfi -i testsrc2=duration=1:size=320x240:rate=30 -c:v libx264 -pix_fmt yuv420p test.mp4
ffmpeg/bin/ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=codec_name,width,height,nb_read_frames test.mp4
ffmpeg/bin/ffmpeg -v error -xerror -i test.mp4 -f null -
SH
```
