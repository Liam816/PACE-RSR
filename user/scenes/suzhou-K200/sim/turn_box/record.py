"""Record a loaded rollout with the standard trajectory fields and contact audit."""
import physics
from constraints.core import ContactLog
from .heavy import Engine


def record(m, cmd, valve_commands):
    engine = Engine(m, cmd)
    observer = ContactLog(m, len(cmd))
    data = physics.record(m, cmd, verbose=False, engine=engine,
                          valve_commands=valve_commands, observe=observer)
    data.update(observer.data)
    return data, engine
