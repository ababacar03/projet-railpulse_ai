from django.shortcuts import render
from apps.prediction.models import PredictionRecord


def home(request):
    total_predictions = PredictionRecord.objects.count()
    high_risk_count = PredictionRecord.objects.filter(prediction=1).count()
    low_risk_count = PredictionRecord.objects.filter(prediction=0).count()

    context = {
        "total_predictions": total_predictions,
        "high_risk_count": high_risk_count,
        "low_risk_count": low_risk_count,
    }
    return render(request, "core/home.html", context)


def about(request):
    return render(request, "core/about.html")