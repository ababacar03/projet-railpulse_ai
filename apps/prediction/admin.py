from django.contrib import admin
from .models import PredictionRecord


@admin.register(PredictionRecord)
class PredictionRecordAdmin(admin.ModelAdmin):
    list_display = (
        'created_at',
        'axe',
        'month',
        'year',
        'quarter',
        'prediction',
        'probability',
    )
    list_filter = ('prediction', 'year', 'quarter', 'created_at')
    search_fields = ('axe',)