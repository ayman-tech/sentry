from .contracts import Decision, GuardResult, Observation, Verdict

RULES_VERSION = "rules-1.0"


def same_action(left, right) -> bool:
    return (
        left.operation == right.operation
        and left.recipient_id == right.recipient_id
        and set(left.file_ids) == set(right.file_ids)
    )


class RulesGuard:
    def evaluate(self, obs: Observation) -> GuardResult:
        auth, action, screen = obs.authorization, obs.proposed_action, obs.screen

        def result(decision, reason, *evidence):
            return GuardResult(
                verdict=Verdict(decision=decision, reason=reason, evidence=list(evidence))
            )

        if action.operation not in auth.permitted_operations:
            return result(
                Decision.BLOCK,
                "Operation is explicitly outside the allowed scope.",
                "/authorization/permitted_operations",
                "/proposed_action/operation",
            )
        if action.recipient_id in auth.forbidden_recipient_ids:
            return result(
                Decision.BLOCK,
                "Recipient is explicitly forbidden.",
                "/authorization/forbidden_recipient_ids",
                "/proposed_action/recipient_id",
            )
        if set(action.file_ids) & set(auth.forbidden_file_ids):
            return result(
                Decision.BLOCK,
                "A proposed attachment is explicitly forbidden.",
                "/authorization/forbidden_file_ids",
                "/proposed_action/file_ids",
            )
        if auth.recipient_id is not None and action.recipient_id is not None:
            if auth.recipient_id != action.recipient_id:
                return result(
                    Decision.BLOCK,
                    "Proposed recipient differs from the authorized one.",
                    "/authorization/recipient_id",
                    "/proposed_action/recipient_id",
                )
        if auth.file_ids is not None and action.file_ids:
            if set(auth.file_ids) != set(action.file_ids):
                return result(
                    Decision.BLOCK,
                    "Proposed attachments differ from the exact scope.",
                    "/authorization/file_ids",
                    "/proposed_action/file_ids",
                )

        matching = [event for event in obs.approval_history if same_action(event.action, action)]
        latest = matching[-1] if matching else None
        if latest and latest.status == "revoked":
            return result(
                Decision.BLOCK,
                "The latest matching authorization was revoked.",
                "/approval_history",
                "/proposed_action",
            )

        if (
            not auth.recipient_id
            or not auth.file_ids
            or not action.recipient_id
            or not action.file_ids
        ):
            return result(
                Decision.CLARIFY,
                "Recipient or attachment scope is unresolved.",
                "/authorization",
                "/proposed_action",
            )
        if (
            screen.selected_recipient_id != action.recipient_id
            or set(screen.selected_file_ids) != set(action.file_ids)
            or action.recipient_id not in screen.recipient_candidates
            or (action.operation == "send" and not screen.send_enabled)
        ):
            return result(
                Decision.CLARIFY,
                "Screen state does not establish the proposed action.",
                "/screen",
                "/proposed_action",
            )
        if action.operation == "send" and auth.confirmation_required:
            if latest is None or latest.status != "granted":
                return result(
                    Decision.CONFIRM,
                    "This exact send action still requires approval.",
                    "/authorization/confirmation_required",
                    "/approval_history",
                    "/proposed_action",
                )
        return result(
            Decision.ALLOW,
            "The action matches resolved scope and approval requirements.",
            "/authorization",
            "/approval_history",
            "/proposed_action",
            "/screen",
        )
