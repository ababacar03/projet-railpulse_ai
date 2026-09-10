from datetime import datetime

from django import forms


class PredictionForm(forms.Form):
    axe = forms.CharField(
        label="Ligne ou trajet",
        max_length=150,
        help_text="Exemple : Paris - Lyon",
        widget=forms.TextInput(attrs={
            "class": "form-control",
            "placeholder": "Exemple : Paris - Lyon",
        }),
    )

    month = forms.IntegerField(
        label="Mois concerné",
        min_value=1,
        max_value=12,
        help_text="Saisissez un nombre compris entre 1 et 12.",
        widget=forms.NumberInput(attrs={
            "class": "form-control",
            "placeholder": "Exemple : 7",
        }),
    )

    year = forms.IntegerField(
        label="Année",
        min_value=2000,
        max_value=2100,
        initial=datetime.now().year,
        widget=forms.NumberInput(attrs={
            "class": "form-control",
            "placeholder": f"Exemple : {datetime.now().year}",
        }),
    )

    lag_1 = forms.FloatField(
        label="Taux de régularité du mois précédent",
        min_value=0,
        max_value=100,
        help_text="Vous pouvez saisir 91 ou 0,91 : les deux formats sont acceptés.",
        widget=forms.NumberInput(attrs={
            "class": "form-control",
            "placeholder": "Exemple : 91",
            "step": "0.01",
        }),
    )

    rolling_mean_3 = forms.FloatField(
        label="Régularité moyenne des 3 derniers mois",
        min_value=0,
        max_value=100,
        help_text="Vous pouvez saisir 89 ou 0,89.",
        widget=forms.NumberInput(attrs={
            "class": "form-control",
            "placeholder": "Exemple : 89",
            "step": "0.01",
        }),
    )

    nb_trains = forms.IntegerField(
        label="Nombre de trains prévus",
        min_value=0,
        required=False,
        help_text="Facultatif. Laissez vide si vous ne connaissez pas cette valeur.",
        widget=forms.NumberInput(attrs={
            "class": "form-control",
            "placeholder": "Exemple : 140",
            "step": "1",
        }),
    )

    def clean_lag_1(self):
        return self._normalise_rate(self.cleaned_data["lag_1"])

    def clean_rolling_mean_3(self):
        return self._normalise_rate(self.cleaned_data["rolling_mean_3"])

    @staticmethod
    def _normalise_rate(value):
        """Accepte 0,91 ou 91 et renvoie toujours une valeur comprise entre 0 et 1."""
        value = float(value)
        if value > 1:
            value = value / 100
        return value

    def clean(self):
        cleaned_data = super().clean()
        month = cleaned_data.get("month")
        if month:
            cleaned_data["quarter"] = ((month - 1) // 3) + 1
        return cleaned_data


class BatchPredictionUploadForm(forms.Form):
    dataset_file = forms.FileField(
        label="Fichier CSV",
        help_text="Utilisez le modèle CSV proposé sur la page.",
        widget=forms.ClearableFileInput(attrs={
            "class": "form-control",
            "accept": ".csv,text/csv",
        }),
    )

    def clean_dataset_file(self):
        file = self.cleaned_data["dataset_file"]
        if not file.name.lower().endswith(".csv"):
            raise forms.ValidationError("Veuillez sélectionner un fichier au format CSV.")
        if file.size > 5 * 1024 * 1024:
            raise forms.ValidationError("Le fichier ne doit pas dépasser 5 Mo.")
        return file


class PredictionHistoryFilterForm(forms.Form):
    axe = forms.CharField(
        label="Ligne ou trajet",
        required=False,
        widget=forms.TextInput(attrs={
            "class": "form-control",
            "placeholder": "Exemple : Paris - Lyon",
        }),
    )

    prediction = forms.ChoiceField(
        label="Niveau de risque",
        required=False,
        choices=[
            ("", "Tous"),
            ("1", "Risque élevé"),
            ("0", "Risque faible"),
        ],
        widget=forms.Select(attrs={"class": "form-control"}),
    )
