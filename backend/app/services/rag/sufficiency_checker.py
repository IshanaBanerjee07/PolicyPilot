class SufficiencyChecker:

    def check(self, retrieved_results):

        # Check whether any evidence was retrieved
        if not retrieved_results:

            return {
                "status": "INSUFFICIENT",
                "is_sufficient": False,
                "reason": "No relevant evidence was found."
            }

        return {
            "status": "SUFFICIENT",
            "is_sufficient": True,
            "reason": "Relevant evidence was retrieved."
        }
