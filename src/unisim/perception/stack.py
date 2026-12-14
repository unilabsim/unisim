"""The reference consumer of the perception contracts.

One :class:`PerceptionStack` binds a ray caster and a batch renderer to one
backend over one body-pose plane. Its code is the frozen reference the
perception co-design names: it calls only the public ``SimBackend``
perception projections and the public plugin contracts, it never branches on
a physics engine, and it never touches a native model, a per-body transfer,
or a backend-private method. A plugin pair that passes
:func:`~unisim.conformance.assert_perception_stack_conformance` through this
class is conformant with UniSim, and UniRay and UniRaster run the same class
in their own test suites.

The module imports no engine SDK and no Torch at import time.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypeAlias

from unisim.errors import UnsupportedCapabilityError

from .providers import require_perception_support, shared_pose_axis

if TYPE_CHECKING:
    from unisim.backend.base import SimBackend

    from .batch_render import BatchRenderer, RenderSceneDescription
    from .descriptors import PoseTensorView
    from .providers import BodyPoseSource
    from .ray_query import RayCaster, RayCollisionDescription

#: Builds a ray caster from the collision descriptor it will materialize.
RayCasterFactory: TypeAlias = Callable[["RayCollisionDescription"], "RayCaster"]
#: Builds a batch renderer from the visual scene it will materialize.
RendererFactory: TypeAlias = Callable[["RenderSceneDescription"], "BatchRenderer"]


class PerceptionStack:
    """One backend, one pose plane, and the plugins that consume it.

    Binding is cold-path work. The stack negotiates the backend's
    ``perception.*`` capabilities, projects the descriptors, and hands each
    one to the factory that builds its plugin, because a caster binds the
    collision companion it is constructed with and both plugins fix their
    output shape at construction. It then binds the pose plane on the one
    body axis both plugins can read and materializes each plugin. After every
    physics boundary a single :meth:`publish` hands the pose view to the ray
    caster as a whole and to the renderer as its zero-copy prefix.

    The stack owns the plugins it built and the pose source it bound; the
    backend stays the caller's.
    """

    def __init__(
        self,
        backend: SimBackend,
        *,
        ray_caster: RayCasterFactory | None = None,
        renderer: RendererFactory | None = None,
        device: Any | None = None,
    ) -> None:
        if ray_caster is None and renderer is None:
            raise ValueError("a perception stack binds a ray caster, a batch renderer, or both")
        required = ["body_pose"]
        if ray_caster is not None:
            required.append("ray_collision")
        if renderer is not None:
            required.append("render_scene")
        require_perception_support(backend.get_perception_capabilities(), *required)
        self.backend = backend
        self.device = device
        self.ray_caster: RayCaster | None = None
        self.renderer: BatchRenderer | None = None
        self.collision: RayCollisionDescription | None = None
        self.render_scene: RenderSceneDescription | None = None
        self.poses: BodyPoseSource | None = None
        self._closed = False
        self._make_caster = ray_caster
        self._make_renderer = renderer
        self._bind()

    def _project(
        self,
    ) -> tuple[tuple[str, ...], RayCollisionDescription | None, RenderSceneDescription | None]:
        """Project the descriptors the bound plugins need and their shared body axis."""
        collision = (
            None if self._make_caster is None else self.backend.get_ray_collision_description()
        )
        render = (
            None if self._make_renderer is None else self.backend.get_render_scene_description()
        )
        assert collision is not None or render is not None
        if collision is None:
            assert render is not None
            return tuple(render.body_names), None, render
        axis = tuple(collision.scene.body_names)
        if render is not None:
            axis = shared_pose_axis(render, collision.scene)
            if axis != tuple(collision.scene.body_names):
                # A caster layout is exactly its scene layout, so the ray
                # scene is projected once more on the shared axis.
                collision = self.backend.get_ray_collision_description(axis)
        return axis, collision, render

    def _bind(self) -> None:
        """Build, bind, and materialize the plugins; on failure close what was built."""
        axis, collision, render = self._project()
        built: list[Any] = []
        try:
            if self._make_caster is not None:
                assert collision is not None
                caster = self._make_caster(collision)
                built.append(caster)
                _require_pose_sync(caster, "get_ray_capabilities", "tensor ray")
                caster.materialize(collision.scene)
                caster.bind_pose_layout(axis)
                self.ray_caster = caster
            if self._make_renderer is not None:
                assert render is not None
                renderer = self._make_renderer(render)
                built.append(renderer)
                _require_pose_sync(renderer, "get_render_capabilities", "tensor render")
                renderer.materialize(render)
                renderer.bind_pose_layout(tuple(render.body_names))
                self.renderer = renderer
            self.poses = self.backend.bind_body_pose(axis, device=self.device)
        except BaseException:
            for plugin in reversed(built):
                plugin.close()
            raise
        self.collision = collision
        self.render_scene = render

    @property
    def body_names(self) -> tuple[str, ...]:
        """Return the body axis of the bound pose plane."""
        assert self.poses is not None
        return tuple(self.poses.body_names)

    def publish(self) -> PoseTensorView:
        """Publish the latest completed physics boundary to every bound plugin.

        The view is authoritative for the latest step or reset: the backend
        refreshes it, so a caller never steps physics to obtain a pose. The
        same view goes to both plugins, so render and ray never disagree about
        where a body is.
        """
        if self._closed or self.poses is None:
            raise RuntimeError("perception stack is closed")
        view = self.poses.pose_view()
        if self.ray_caster is not None:
            self.ray_caster.update_pose_tensor(view)
        if self.renderer is not None and self.render_scene is not None:
            self.renderer.update_pose_tensor(view.select(self.render_scene.body_names))
        return view

    def rebuild(self) -> None:
        """Re-read the descriptors and rebuild every bound plugin on the cold path.

        A body axis that changed rebinds the pose plane, because a bound
        layout is fixed for its lifetime. Both plugin pose layouts are bound
        again; the renderer's cameras stay the caller's to bind again.
        """
        if self._closed or self.poses is None:
            raise RuntimeError("perception stack is closed")
        for plugin, read in (
            (self.ray_caster, "get_ray_capabilities"),
            (self.renderer, "get_render_capabilities"),
        ):
            if plugin is not None and not getattr(plugin, read)().supports_rebuild:
                raise UnsupportedCapabilityError(
                    f"{type(plugin).__name__} does not support rebuild; close the stack and "
                    "bind a new one"
                )
        axis, collision, render = self._project()
        if axis != tuple(self.poses.body_names):
            self.poses.close()
            self.poses = self.backend.bind_body_pose(axis, device=self.device)
        if self.ray_caster is not None:
            assert collision is not None
            self.ray_caster.rebuild(collision)
            self.ray_caster.bind_pose_layout(axis)
        if self.renderer is not None:
            assert render is not None
            self.renderer.rebuild(render)
            self.renderer.bind_pose_layout(tuple(render.body_names))
        self.collision = collision
        self.render_scene = render

    def close(self) -> None:
        """Close the plugins and the pose source this stack owns; idempotent."""
        if self._closed:
            return
        self._closed = True
        errors: list[Exception] = []
        for owner in (self.ray_caster, self.renderer, self.poses):
            if owner is None:
                continue
            try:
                owner.close()
            except Exception as error:  # noqa: BLE001 - close every owner, then report
                errors.append(error)
        if errors:
            raise ExceptionGroup("closing the perception stack failed", errors)


def _require_pose_sync(plugin: Any, read: str, profile: str) -> None:
    """Fail closed when a plugin cannot alias the pose view of the stack."""
    if not getattr(plugin, read)().supports_tensor_pose_sync:
        raise UnsupportedCapabilityError(
            f"{type(plugin).__name__} does not support tensor pose sync; a perception "
            f"stack binds plugins with the {profile} profile only"
        )


__all__ = ["PerceptionStack", "RayCasterFactory", "RendererFactory"]
