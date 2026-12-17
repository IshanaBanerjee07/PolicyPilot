from app.schemas.routing import RoutingDecision

decision = RoutingDecision(
    complexity="complex",
    selected_provider="gemini",
    reason="Requires comparison across multiple regulatory provisions."
)

print(decision.model_dump())