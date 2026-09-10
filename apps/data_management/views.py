from django.shortcuts import render, redirect, get_object_or_404
from django.contrib import messages
from .models import Dataset
from .forms import DatasetUploadForm


def dataset_list(request):
    datasets = Dataset.objects.all().order_by("-uploaded_at")
    return render(
        request,
        "data_management/dataset_list.html",
        {"datasets": datasets}
    )


def upload_dataset(request):
    if request.method == "POST":
        form = DatasetUploadForm(request.POST, request.FILES)
        if form.is_valid():
            form.save()
            messages.success(request, "Le jeu de données a bien été téléversé.")
            return redirect("data_management:dataset_list")
    else:
        form = DatasetUploadForm()

    return render(request, "data_management/upload_data.html", {"form": form})


def reset_datasets(request):
    if request.method == "POST":
        datasets = Dataset.objects.all()
        count = datasets.count()

        for dataset in datasets:
            if getattr(dataset, "file", None):
                dataset.file.delete(save=False)
            if getattr(dataset, "processed_file", None):
                dataset.processed_file.delete(save=False)
            dataset.delete()

        messages.success(request, f"Réinitialisation terminée : {count} dataset(s) supprimé(s).")

    return redirect("data_management:dataset_list")


def dataset_detail(request, dataset_id):
    dataset = get_object_or_404(Dataset, id=dataset_id)
    return render(request, "data_management/dataset_detail.html", {"dataset": dataset})