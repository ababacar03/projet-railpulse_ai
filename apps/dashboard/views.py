import json

from django.db.models import Avg, Count
from django.db.models.functions import TruncDate
from django.shortcuts import render

from apps.prediction.models import PredictionRecord


def dashboard_home(request):
    predictions = PredictionRecord.objects.all().order_by('-created_at')

    total_predictions = predictions.count()
    high_risk_count = predictions.filter(prediction=1).count()
    low_risk_count = predictions.filter(prediction=0).count()

    high_risk_rate = 0
    if total_predictions > 0:
        high_risk_rate = round((high_risk_count / total_predictions) * 100, 2)

    avg_probability = predictions.aggregate(avg_prob=Avg('probability'))['avg_prob']
    avg_probability = round(avg_probability, 3) if avg_probability is not None else None

    predictions_by_day = (
        predictions
        .annotate(day=TruncDate('created_at'))
        .values('day')
        .annotate(total=Count('id'))
        .order_by('day')
    )

    chart_dates = [item['day'].strftime('%d/%m/%Y') for item in predictions_by_day if item['day']]
    chart_totals = [item['total'] for item in predictions_by_day]

    risk_distribution_labels = ['Risque faible', 'Risque élevé']
    risk_distribution_values = [low_risk_count, high_risk_count]

    latest_predictions = predictions[:10]

    context = {
        'page_title': 'Dashboard',
        'total_predictions': total_predictions,
        'high_risk_count': high_risk_count,
        'low_risk_count': low_risk_count,
        'high_risk_rate': high_risk_rate,
        'avg_probability': avg_probability,
        'latest_predictions': latest_predictions,
        'chart_dates_json': json.dumps(chart_dates),
        'chart_totals_json': json.dumps(chart_totals),
        'risk_distribution_labels_json': json.dumps(risk_distribution_labels),
        'risk_distribution_values_json': json.dumps(risk_distribution_values),
    }
    return render(request, 'dashboard/dashboard.html', context)