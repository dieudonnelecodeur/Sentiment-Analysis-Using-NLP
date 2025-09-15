from django.urls import path
from .views import FileUploadView, RecommendationView


urlpatterns = [
    path('upload/', FileUploadView.as_view(), name='file-upload'),
    path('recommandation/', RecommendationView.as_view(), name='recommandation'),
]
