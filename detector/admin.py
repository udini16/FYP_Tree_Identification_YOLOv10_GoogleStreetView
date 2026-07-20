# Register your models here.
from django.contrib import admin
from .models import ScannedTree, CollectedTrainingData

@admin.register(ScannedTree)
class ScannedTreeAdmin(admin.ModelAdmin):
    list_display = ('species', 'est_height', 'est_distance', 'confidence', 'created_at')
    list_filter = ('species', 'method')
    search_fields = ('species',)

# --- NEW: Register CollectedTrainingData ---
@admin.register(CollectedTrainingData)
class CollectedTrainingDataAdmin(admin.ModelAdmin):
    # This controls what columns you see in the list
    list_display = ('label', 'filename', 'latitude', 'longitude', 'created_at')
    
    # This adds a filter sidebar
    list_filter = ('label', 'created_at')
    
    # This adds a search box
    search_fields = ('label', 'filename')