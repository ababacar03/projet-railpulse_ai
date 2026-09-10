from django.contrib import admin
from .models import Dataset


@admin.register(Dataset)
class DatasetAdmin(admin.ModelAdmin):
    list_display = (
        'name',
        'filename',
        'uploaded_at',
        'is_active',
        'preprocessing_status',
        'target_column',
    )
    list_filter = ('is_active', 'uploaded_at', 'preprocessing_status')
    search_fields = ('name', 'description')