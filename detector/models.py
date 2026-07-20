from django.db import models

# Create your models here.
class ScannedTree(models.Model):
    species = models.CharField(max_length=100)
    confidence = models.FloatField()
    est_height = models.FloatField()
    est_distance = models.FloatField()
    method = models.CharField(max_length=50)  # "Ground" or "Stadia"
    latitude = models.FloatField()
    longitude = models.FloatField()
    image_path = models.CharField(max_length=255)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.species} ({self.created_at})"
    
# --- NEW MODEL FOR DATA COLLECTION ---
class CollectedTrainingData(models.Model):
    label = models.CharField(max_length=100)
    latitude = models.FloatField()
    longitude = models.FloatField()
    heading = models.FloatField()
    pitch = models.FloatField()
    filename = models.CharField(max_length=255)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.label} - {self.filename}"