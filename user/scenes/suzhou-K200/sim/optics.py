"""K200 camera calibration and scene-specific rendering preferences."""
from foundation.rendering import Renderer

if __package__:
    from .onboard import MODELS
    from .studio import Studio
else:
    from onboard import MODELS
    from studio import Studio


class Render(Renderer):
    """Calibrated head and fisheye plus the station's standard MJCF views."""

    def __init__(self, m, samples=1, rays=1, static_cache=True, *, library_dir=None,
                 use_preferences=True):
        prefs = {}
        if use_preferences:
            if __package__:
                from .preferences import rendering
            else:
                from preferences import rendering
            prefs = rendering()
        super().__init__(
            m,
            studio=Studio(m, environment_blur=2., library_dir=library_dir),
            samples=prefs.get('samples', samples),
            rays=prefs.get('rays', rays),
            static_cache=prefs.get('static_cache', static_cache),
            cached_cameras=('head', 'front_fisheye', 'overview'),
            calibration=MODELS,
            # Skip the opaque CAD shell surrounding each optical centre.
            near={'head': .055, 'front_fisheye': .120},
        )
