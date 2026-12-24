"""Task rules run against the actual simulated episode, before it is published."""
from dataclasses import dataclass
from typing import Any, Callable


class Violation(ValueError):
    """A failed rule disqualifies this episode."""


def require(condition, message):
    if not condition:
        raise Violation(message)


@dataclass(frozen=True)
class Episode:
    model: Any
    data: dict
    events: dict

    @property
    def dt(self):
        return self.model.opt.timestep


@dataclass(frozen=True)
class RuleSet:
    task: str
    checks: tuple[Callable[[Episode], dict], ...]

    def validate(self, episode):
        report = {}
        for check in self.checks:
            name = check.__name__
            require(name not in report, f"Duplicate rule {name}")
            try:
                report[name] = check(episode)
            except ValueError as exc:
                raise Violation(f"{self.task}/{name}: {exc}") from exc
        return report
