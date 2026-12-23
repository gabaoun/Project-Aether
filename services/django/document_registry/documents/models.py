from typing import ClassVar

from django.db import models


class Document(models.Model):
    """
    A registered document with its tags and review status. The main FastAPI
    app does not read this table.
    """

    source_uri = models.CharField(max_length=2048, unique=True)
    title = models.CharField(max_length=255)
    tags = models.JSONField(default=list, blank=True)
    reviewed = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering: ClassVar[list[str]] = ["-created_at"]

    def __str__(self) -> str:
        return self.title
