"""Các thao tác nhạy cảm phải được chặn bằng code, không dựa vào lời hứa của model."""
from ai_service.llm.prompt_loader import load_policies, response_text
from shared.schemas import GuardrailDecision, GuardrailDecisionType as Decision


class Guardrail:
    def __init__(self):
        self.policy = load_policies()

    def check_asr(self, asr):
        if asr is None:
            return True
        return (bool(asr.normalized_text.strip())
                and asr.avg_logprob >= self.policy["asr"]["min_avg_logprob"]
                and asr.no_speech_prob < self.policy["asr"]["max_no_speech_prob"])

    def check(self, call, state, product=None):
        args = call.arguments
        key = f"{call.name}.{args.get('action', '')}"
        risk = self.policy["risk_levels"].get(key, self.policy["risk_levels"][call.name])
        decision, question, missing = Decision.EXECUTE, None, []
        if call.name in ("apply_vouchers", "prepare_checkout") and not state.cart.items:
            decision, question = Decision.CLARIFY, response_text("empty_cart")
        elif call.name == "manage_cart" and args["action"] in ("add", "update") and product:
            variants = args.get("variants", {})
            if args["action"] == "update":
                current = next((p for p in state.cart.items if p.product_id == args.get("product_id")), None)
                if current:
                    variants = {**current.selected_variants, **variants}
            missing = [key for key in product.variants if not variants.get(key)]
            invalid = [key for key, value in variants.items()
                       if key not in product.variants or value not in product.variants[key]]
            if missing or invalid:
                decision = Decision.CLARIFY
                question = response_text("invalid_variant" if invalid else "missing_variants",
                                         fields=missing, options=product.variants)
        elif call.name == "prepare_checkout":
            if not args.get("address_label") and not state.default_address:
                decision, question = Decision.CLARIFY, response_text("missing_address")
                missing = ["address_label"]
            else:
                decision = Decision.CONFIRM_PIN
        elif call.name == "manage_orders" and args["action"] == "cancel":
            decision = Decision.CONFIRM_CANCEL
            question = response_text("confirm_cancel", order_id=args["order_id"], reason=args["cancel_reason"])
        return GuardrailDecision(decision=decision, risk_level=risk,
                                 reason=decision.value, question=question, missing_fields=missing)
