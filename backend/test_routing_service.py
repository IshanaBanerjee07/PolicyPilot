from app.services.llm.routing_service import RoutingService

router = RoutingService()

questions = [
    "What is regulatory compliance?",
    "Explain the meaning of this policy clause.",
    "Compare two regulatory provisions.",
    "Identify conflicts between different policies.",
    "What are the implications of a regulatory amendment?",
    "Summarize the responsibilities of a compliance officer.",
    "What is the effective date of this regulation?",
    "Explain how the amendment affects obligations under three different policies.",
    "List the reporting requirements mentioned in this document.",
    "Determine whether the exception in Section 4 overrides the obligation in Section 2."
    ]

for question in questions:

    decision = router.classify_query(question)

    print("\nQuestion:", question)
    print("Complexity:", decision.complexity.value)
    print("Provider:", decision.selected_provider.value)
    print("Reason:", decision.reason)
