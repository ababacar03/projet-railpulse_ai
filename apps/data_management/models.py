from django.db import models


class Dataset(models.Model):
    name = models.CharField(max_length=150, verbose_name="Nom du dataset")
    description = models.TextField(blank=True, null=True, verbose_name="Description")
    file = models.FileField(upload_to='uploads/datasets/', verbose_name="Fichier CSV")
    uploaded_at = models.DateTimeField(auto_now_add=True, verbose_name="Date d'upload")
    updated_at = models.DateTimeField(auto_now=True, verbose_name="Dernière mise à jour")
    is_active = models.BooleanField(default=True, verbose_name="Actif")

    processed_file = models.FileField(
        upload_to='processed/',
        blank=True,
        null=True,
        verbose_name="Fichier prétraité"
    )
    preprocessing_status = models.CharField(
        max_length=30,
        default='not_processed',
        verbose_name="Statut de prétraitement"
    )
    target_column = models.CharField(
        max_length=100,
        blank=True,
        null=True,
        verbose_name="Colonne cible"
    )
    feature_columns = models.TextField(
        blank=True,
        null=True,
        verbose_name="Colonnes de features"
    )

    class Meta:
        ordering = ['-uploaded_at']
        verbose_name = "Dataset"
        verbose_name_plural = "Datasets"

    def __str__(self):
        return self.name

    @property
    def filename(self):
        return self.file.name.split('/')[-1]

    @property
    def processed_filename(self):
        if self.processed_file:
            return self.processed_file.name.split('/')[-1]
        return None