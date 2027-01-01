"""Example: every skill always uses the "weights" form."""


class Policy:
    def choose(self, skill_id, history):
        return "weights"
