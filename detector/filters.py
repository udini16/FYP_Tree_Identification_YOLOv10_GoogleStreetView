# filters.py
import django_filters
from .models import ScannedTree  # Replace with your actual model name

class TreeFilter(django_filters.FilterSet):
    # 'icontains' allows partial searches (e.g. searching "Coco" finds "Coconut Palm")
    species = django_filters.CharFilter(field_name='species', lookup_expr='icontains', label='Tree Species')
    
    # Exact match for method (dropdown style)
    method = django_filters.ChoiceFilter(choices=[
        ('Stadia', 'Stadia'),
        ('Ground', 'Ground')
    ])

    # Exact match for location so we can filter by "Same Lat+Long"
    location = django_filters.CharFilter(field_name='location', lookup_expr='exact', label='Coordinates')

    class Meta:
        model = ScannedTree
        fields = ['species', 'method', 'location']