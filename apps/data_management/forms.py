from django import forms
from .models import Dataset


class DatasetUploadForm(forms.ModelForm):
    class Meta:
        model = Dataset
        fields = ['name', 'description', 'file']
        widgets = {
            'name': forms.TextInput(attrs={
                'class': 'form-control',
                'placeholder': 'Exemple : Régularité mensuelle SNCF'
            }),
            'description': forms.Textarea(attrs={
                'class': 'form-control',
                'placeholder': 'Décrivez brièvement le contenu du dataset...',
                'rows': 4
            }),
            'file': forms.ClearableFileInput(attrs={
                'class': 'form-control'
            }),
        }

    def clean_file(self):
        file = self.cleaned_data.get('file')

        if file:
            if not file.name.endswith('.csv'):
                raise forms.ValidationError("Seuls les fichiers CSV sont autorisés.")

            if file.size > 10 * 1024 * 1024:
                raise forms.ValidationError("Le fichier ne doit pas dépasser 10 Mo.")

        return file