from django.urls import path
from . import views

app_name = 'prediction'

urlpatterns = [
    path('', views.prediction_home, name='prediction_home'),
    path('history/', views.prediction_history, name='prediction_history'),
    path('history/export/', views.export_prediction_history_csv, name='export_prediction_history_csv'),
    path('evaluation/', views.model_evaluation, name='model_evaluation'),
    path('about-model/', views.model_about, name='model_about'),
]