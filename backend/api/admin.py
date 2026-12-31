
import logging

from django.contrib import admin
from .models import Document
from .services.pdf_processor import extract_text_from_pdf
from .services.vector_store import index_document

logger = logging.getLogger(__name__)


@admin.register(Document)
class DocumentAdmin(admin.ModelAdmin):
    list_display = ("title", "status", "created_at")
    readonly_fields = ("extracted_text",)

    def save_model(self, request, obj, form, change):
        super().save_model(request, obj, form, change)

        if not change:
            try:
                extracted_text = extract_text_from_pdf(obj.file.path)

                obj.extracted_text = extracted_text
                obj.save(update_fields=["extracted_text"])

                index_document(
                    document_id=obj.id,
                    title=obj.title,
                    text=extracted_text,
                )

                obj.status = "processed"
                obj.save(update_fields=["status"])

            except Exception:
                logger.exception(
                    "Document processing failed for document %s",
                    obj.pk,
                )
                obj.status = "failed"
                obj.save(update_fields=["status"])
