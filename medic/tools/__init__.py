from medic.tools.specialists import (  # noqa: F401
    TOOL_DEFINITION as ASSIGN_SPECIALISTS_DEFINITION,
    TOOL_SCHEMA as ASSIGN_SPECIALISTS_SCHEMA,
    apply_assignments,
    assign_specialists,
    resolve_required_competency,
)
from medic.tools.supplies import (  # noqa: F401
    TOOL_SCHEMA as ALLOCATE_SUPPLIES_SCHEMA,
    allocate_supplies,
    apply_allocation,
    infer_required_items,
    load_supply_rules,
)
