from typing import ClassVar

from django.db import models


class Document(models.Model):
    """
    Metadata/review registry for documents ingested into Project Aether's
    search index. Deliberately owns its
    own table: a read/write surface for tagging and review status.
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
