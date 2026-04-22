import re
from src.domain.value_objects.conversation_stage import ConversationStage

class ValidationService:

    NAME_PATTERN = re.compile(r"^[A-Za-z\s]{2,}$")
    EMAIL_PATTERN = re.compile(r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$")

    def validate_name(self, name: str) -> tuple[bool, str]:
        name = name.strip()
        if not name:
            return False, "Name cannot be empty. Please enter your full name."
        if not self.NAME_PATTERN.match(name):
            return False, "Name must contain only letters and spaces (minimum 2 characters)."
        return True, ""

    def validate_email(self, email: str) -> tuple[bool, str]:
        email = email.strip()
        if not email:
            return False, "Email cannot be empty. Please enter your email address."
        if not self.EMAIL_PATTERN.match(email):
            return False, "Please enter a valid email address (e.g., name@example.com)."
        return True, ""
