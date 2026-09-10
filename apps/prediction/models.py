from django.db import models


class PredictionRecord(models.Model):
    axe = models.CharField(max_length=150, default="Inconnu", verbose_name="Axe ferroviaire")
    month = models.IntegerField(verbose_name="Mois")
    year = models.IntegerField(verbose_name="Année")
    quarter = models.IntegerField(verbose_name="Trimestre")
    lag_1 = models.FloatField(verbose_name="Taux de régularité du mois précédent")
    rolling_mean_3 = models.FloatField(verbose_name="Moyenne glissante 3 mois")

    nb_trains = models.FloatField(
        blank=True,
        null=True,
        verbose_name="Nombre de trains"
    )
    nb_trains_en_retard = models.FloatField(
        blank=True,
        null=True,
        verbose_name="Nombre de trains en retard"
    )

    prediction = models.IntegerField(verbose_name="Prédiction")
    probability = models.FloatField(
        blank=True,
        null=True,
        verbose_name="Probabilité"
    )

    created_at = models.DateTimeField(auto_now_add=True, verbose_name="Date de création")

    class Meta:
        ordering = ['-created_at']
        verbose_name = "Historique de prédiction"
        verbose_name_plural = "Historiques de prédiction"

    def __str__(self):
        label = "Retard" if self.prediction == 1 else "Pas de retard"
        return f"{self.axe} - {label} - {self.created_at.strftime('%d/%m/%Y %H:%M')}"