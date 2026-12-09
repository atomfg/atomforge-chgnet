from atomforge_core.env.env import EnvironmentSpec
from atomforge_core.env.factory import (
    DependencySummary,
    environment_factory_from_callable,
)

tested_requirements = ("chgnet==0.4.2", "ase==3.29.0", "torch==2.14.0")
latest_requirements = ("chgnet>=0.4.2", "ase>=3.29.0", "torch>=2.14.0")
environment_profiles = {
    "tested": EnvironmentSpec(
        name="atomforge-chgnet-env",
        python="==3.12.*",
        requirements=tested_requirements,
    ),
    # Below 3.13: chgnet 0.4.2 (the latest) has wheels only up to CPython
    # 3.12; its sdist compiles Cython extensions.
    "latest": EnvironmentSpec(
        name="atomforge-chgnet-env",
        python=">=3.12,<3.13",
        requirements=latest_requirements,
    ),
}

CHGNetEnvironmentFactory = environment_factory_from_callable(
    lambda spec: environment_profiles[spec.environment_profile],
    DependencySummary(
        possible_requirements=tested_requirements + latest_requirements,
        possible_python=("==3.12.*", ">=3.12,<3.13"),
    ),
)
