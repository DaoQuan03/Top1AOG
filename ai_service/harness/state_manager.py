"""State trong RAM cho bản demo một worker; khóa phiên nằm ở main.py."""
from ai_service.llm.prompt_loader import load_policies
from shared.schemas import ProductBrief, SessionState


class StateManager:
    def __init__(self):
        self.sessions = {}
        self.policy = load_policies()["session"]

    def get(self, session_id):
        if session_id not in self.sessions:
            self.sessions[session_id] = SessionState(session_id=session_id)
        return self.sessions[session_id]

    def context(self, state):
        data = state.model_dump(mode="json", exclude={"history"})
        data["last_viewed_products"] = data["last_viewed_products"][:self.policy["prompt_products"]]
        data["cart"]["total_quantity"] = sum(item.quantity for item in state.cart.items)
        return data

    def remember(self, state, user, reply):
        state.history.extend([{"role": "user", "content": user},
                              {"role": "assistant", "content": reply}])
        state.history = state.history[-self.policy["history_messages"]:]

    def update(self, state, name, result):
        if name == "search_products":
            state.last_viewed_products = [
                ProductBrief(index=i, **p.model_dump(include={
                    "product_id", "name", "brand", "price", "rating", "variants",
                })) for i, p in enumerate(result.items, 1)
            ]
            state.active_filters = result.applied_filters
        if hasattr(result, "cart"):
            state.cart = result.cart
