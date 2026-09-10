from django.urls import path
from . import views

app_name = "data_management"

urlpatterns = [
    path("", views.dataset_list, name="dataset_list"),
    path("upload/", views.upload_dataset, name="upload_dataset"),
    path("reset/", views.reset_datasets, name="reset_datasets"),
    path("<int:dataset_id>/", views.dataset_detail, name="dataset_detail"),
]