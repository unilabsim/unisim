"""SDK-free declarations for the finite-element scene lifecycle."""

from __future__ import annotations

from unisim.capabilities.declarations import (
    CapabilityDeclaration,
    CapabilityReport,
    CapabilityScope,
    SupportLevel,
)
from unisim.manifest import DEFORMABLE_BACKEND_SPECS


def get_deformable_capabilities(
    backend_type: str, *, profile: str = "deformable"
) -> CapabilityReport:
    """Describe the declared soft-body features without loading any runtime."""
    if profile == "coupled":
        return _coupled_capabilities(backend_type)
    if profile != "deformable":
        raise ValueError(f"unknown deformable profile {profile!r}")
    if backend_type not in {spec.name for spec in DEFORMABLE_BACKEND_SPECS}:
        raise ValueError(f"unknown UniSim deformable backend: {backend_type!r}")
    shell_only_volume = backend_type == "superdex"
    features = (
        (
            "deformable.volume",
            SupportLevel.EXACT,
            "Authored tetrahedral simulation mesh"
            if not shell_only_volume
            else "Authored tetrahedral simulation mesh on one CPU Scene per environment",
        ),
        (
            "deformable.surface",
            SupportLevel.UNSUPPORTED
            if shell_only_volume
            else SupportLevel.EXACT,
            "SuperDex 1.3.0 publishes no shell actor binding"
            if shell_only_volume
            else "Authored triangle shell simulation mesh",
        ),
        (
            "deformable.state.host",
            SupportLevel.APPROXIMATE if shell_only_volume else SupportLevel.EXACT,
            "Root-transformed nodal positions; velocities are a backward finite difference"
            if shell_only_volume
            else "Ordered float32 host nodal snapshots",
        ),
        ("deformable.reset.selected", SupportLevel.EXACT, "Selected-environment nodal commits"),
        ("deformable.material", SupportLevel.APPROXIMATE, "Native constitutive law and solver"),
        ("deformable.state.tensor", SupportLevel.UNSUPPORTED, "Only explicit host state I/O"),
        ("deformable.articulation", SupportLevel.UNSUPPORTED, "Standalone finite-element scene"),
        (
            "deformable.state.velocity",
            SupportLevel.APPROXIMATE if shell_only_volume else SupportLevel.EXACT,
            "SuperDex exposes no nodal velocity query; published velocities are finite differences"
            if shell_only_volume
            else "Native nodal velocities",
        ),
        (
            "deformable.state.tensor_snapshot",
            SupportLevel.EXACT if backend_type == "libuipc" else SupportLevel.UNSUPPORTED,
            "Native device-to-device FEM accessor snapshots"
            if backend_type == "libuipc"
            else "No device snapshot accessor",
        ),
        (
            "deformable.force.host",
            SupportLevel.EXACT if backend_type == "libuipc" else SupportLevel.UNSUPPORTED,
            "Native FEM external force attributes"
            if backend_type == "libuipc"
            else "No portable host nodal force channel",
        ),
        ("deformable.state.alias", SupportLevel.UNSUPPORTED, "No standalone live tensor alias"),
        ("deformable.force.tensor", SupportLevel.UNSUPPORTED, "No standalone tensor force channel"),
    )
    return CapabilityReport(
        CapabilityScope(backend_type, "deformable"),
        tuple(CapabilityDeclaration(*feature) for feature in features),
    )


def _coupled_capabilities(backend_type: str) -> CapabilityReport:
    exact = SupportLevel.EXACT
    unsupported = SupportLevel.UNSUPPORTED
    coupled = backend_type in {"mjwarp", "newton", "isaacsim", "enjade", "libuipc"}
    portable = backend_type in {"mjwarp", "newton", "isaacsim", "libuipc"}
    newton = backend_type == "newton"
    libuipc = backend_type == "libuipc"
    features = (
        (
            "deformable.articulation",
            exact if coupled else unsupported,
            "Native rigid/deformable contact" if coupled else "No coupled articulation adapter",
        ),
        (
            "deformable.articulation.volume_feedback",
            exact if portable else SupportLevel.UNKNOWN if coupled else unsupported,
            "Volume contact feedback verified on articulated body"
            if portable
            else "No portable volume feedback acceptance for this profile",
        ),
        (
            "deformable.articulation.surface_feedback",
            exact if newton else SupportLevel.UNKNOWN if coupled else unsupported,
            "Shell contact feedback on articulated body"
            if newton
            else (
                "PhysX beta surface contact was observed without reciprocal plate impulse"
                if backend_type == "isaacsim"
                else "No portable surface feedback acceptance"
            ),
        ),
        (
            "deformable.scene",
            exact if portable else unsupported,
            "Portable SceneCfg meshes" if portable else "Portable coupled meshes unavailable",
        ),
        ("deformable.volume", exact if coupled else unsupported, "Tetrahedral simulation mesh"),
        ("deformable.surface", exact if coupled else unsupported, "Triangle shell simulation mesh"),
        (
            "deformable.state.tensor",
            exact if coupled else unsupported,
            "Stable live device-resident nodal views" if coupled else "No coupled device state",
        ),
        (
            "deformable.state.alias",
            exact if newton else unsupported,
            "Alias of native parent-model state" if newton else "No native solver-state alias",
        ),
        (
            "deformable.state.write_tensor",
            exact if portable else unsupported,
            "Selected Torch nodal-state commits through explicit host ingress"
            if libuipc
            else "Selected device nodal-state commits"
            if portable
            else "No selected device nodal writes",
        ),
        (
            "deformable.force.tensor",
            exact if backend_type in {"mjwarp", "newton", "libuipc"} else unsupported,
            "Persistent native nodal forces"
            if backend_type in {"mjwarp", "newton"}
            else "CUDA tensor controls with explicit host effort ingress"
            if libuipc
            else "No native device nodal force channel",
        ),
        (
            "deformable.reset.selected",
            exact if coupled else unsupported,
            "Selected nodal reset in the rigid lifecycle" if coupled else "No coupled nodal reset",
        ),
    )
    return CapabilityReport(
        CapabilityScope(backend_type, "coupled"),
        tuple(CapabilityDeclaration(*feature) for feature in features),
    )
