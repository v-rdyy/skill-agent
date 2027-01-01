"""Example: every skill always uses the "notes" form."""


class Policy:
    def choose(self, skill_id, history):
        return "notes"
