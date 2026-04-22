from __future__ import annotations


class DuplicateDocumentError(Exception):
    def __init__(self, existing_filename: str, uploaded_at: str):
        self.existing_filename = existing_filename
        self.uploaded_at = str(uploaded_at)
        super().__init__(f"Duplicate file: '{existing_filename}' was already uploaded at {uploaded_at}")
