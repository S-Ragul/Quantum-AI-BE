from __future__ import annotations

from langchain_core.tools import tool

from src.domain.interfaces.services.i_file_storage_service import IFileStorageService


_KEYWORD_TO_LABEL: dict[str, str] = {
    "cloud": "Cloud Services",
    "cybersecurity": "Cybersecurity",
    "security": "Cybersecurity",
    "ai": "AI/ML Solutions",
    "ml": "AI/ML Solutions",
    "ai/ml": "AI/ML Solutions",
}


def make_get_brochure_tool(file_storage_service: IFileStorageService):
    """Factory that injects file_storage_service into the tool via closure."""

    @tool
    def get_brochure(brochure_name: str) -> str:
        """Retrieve a download link for a requested."""
        key = brochure_name.strip().lower()

        matched_label: str | None = None
        for keyword, label in _KEYWORD_TO_LABEL.items():
            if keyword in key:
                matched_label = label
                break

        if matched_label is None:
            return (
                "I couldn't identify that brochure. "
                "Available brochures: Cloud Services, Cybersecurity, AI/ML Solutions. "
                "Which one would you like?"
            )

        try:
            available_files = file_storage_service.list_files()
            search_term = matched_label.lower().replace("/", "").replace(" ", "_")
            matched_file: str | None = next(
                (
                    f for f in available_files
                    if search_term.replace("_", "") in f.lower().replace("_", "").replace("-", "")
                ),
                None,
            )
        except Exception:
            matched_file = None

        if matched_file:
            try:
                url = file_storage_service.get_presigned_url(matched_file, expires=3600)
                return (
                    f"Here is your download link for the **{matched_label}** brochure (valid for 1 hour):\n"
                    f"{url}\n\n"
                    f"Is there anything else I can help you with?"
                )
            except Exception:
                pass

        return (
            f"Our {matched_label} brochure is available. "
            f"Please contact NexaTech directly to receive it. "
            f"Is there anything else I can help you with?"
        )

    return get_brochure
