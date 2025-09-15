from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from .serializers import UploadedFileSerializer
import pandas as pd
from django.http import JsonResponse
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from io import BytesIO
import requests
from dotenv import load_dotenv
import os
load_dotenv()



MODEL_URL = os.getenv('MODEL_URL')
VECTORIZER_URL = os.getenv('VECTORIZER_URL')


def load_model_from_url(url):
    response = requests.get(url)
    response.raise_for_status()  # Vérifie qu'il n'y a pas d'erreur dans la requête
    return joblib.load(BytesIO(response.content))

# Remplacer les chemins locaux par les URLs
model = load_model_from_url(MODEL_URL)
vector = load_model_from_url(VECTORIZER_URL)




def sentiment_analyser(model, vectorizer, texts):
    """
    Analyse le sentiment d'une liste de textes.

    :param model: Modèle de régression logistique pré-entraîné
    :param vectorizer: Instance de TfidfVectorizer entraînée
    :param texts: Liste de textes à analyser
    :return: Liste des prédictions des sentiments sous forme de chaînes
    """
    # Transformer les textes en vecteurs TF-IDF
    vects = vectorizer.transform(texts)

    # Prédire les sentiments (renvoie une liste de 0, 1 ou 2)
    sentiments = model.predict(vects)

    # Mapping des résultats numériques à des labels textuels
    sentiment_mapping = {0: 'négatif', 1: 'neutre', 2: 'positif'}

    # Retourner la liste des labels correspondants
    return [sentiment_mapping.get(sentiment, 'inconnu') for sentiment in sentiments]




class FileUploadView(APIView):
    def post(self, request, *args, **kwargs):
        file_serializer = UploadedFileSerializer(data=request.data)
        if file_serializer.is_valid():
            file_serializer.save()

            # Traitement du fichier après sauvegarde
            uploaded_file = file_serializer.instance.file
            file_path = uploaded_file.path

            try:
                # Charger le fichier en fonction de son extension
                if uploaded_file.name.endswith('.csv'):
                    data = pd.read_csv(file_path)
                elif uploaded_file.name.endswith(('.xls', '.xlsx')):
                    data = pd.read_excel(file_path)
                else:
                    return Response({"error": "Format de fichier non supporté. Veuillez utiliser un fichier .csv ou Excel."}, status=status.HTTP_400_BAD_REQUEST)

                # Vérifier que la colonne "commentaire" existe
                if 'commentaire' not in data.columns:
                    return Response({"error": "La colonne 'commentaire' est manquante dans le fichier."}, status=status.HTTP_400_BAD_REQUEST)

                # Extraire les commentaires
                commentaires = data['commentaire'].astype(str)  # Convertir tous les commentaires en texte


                # Transformer les commentaires en vecteurs TF-IDF
                test_vector = vector.transform(commentaires)

                # Prédire le sentiment des commentaires
                predictions = model.predict(test_vector)
                reponse = sentiment_analyser(model, vector, commentaires)
                # sentiments = sentiment_analyser(sentiment_model, vectorizer, commentaires)


                # Initialiser le dictionnaire pour classer les résultats
                results = {
                    'positif': [],
                    'negatif': [],
                    'neutre': []
                }

                # Parcourir les commentaires et leurs prédictions pour les classer
                for commentaire, prediction in zip(commentaires, reponse):
                    if prediction == 'positif':
                        results['positif'].append(commentaire)
                    elif prediction == 'négatif':
                        results['negatif'].append(commentaire)
                    else:
                        results['neutre'].append(commentaire)
                

                total = len(predictions)
                positive_count = len(results['positif'])
                negative_count = len(results['negatif'])
                neutral_count = len(results['neutre'])


                return Response({
                    'total': total,
                    'Positive': round(positive_count*100/total, 2),
                    'Negative': round(negative_count*100/total, 2),	
                    'Neutral': round(neutral_count*100/total, 2)
                })

                
  

            except Exception as e:
                return Response({"error": str(e)}, status=status.HTTP_400_BAD_REQUEST)
        else:
            return Response(file_serializer.errors, status=status.HTTP_400_BAD_REQUEST)
        



class RecommendationView(APIView):
    def post(self, request, *args, **kwargs):
        file_serializer = UploadedFileSerializer(data=request.data)
        if file_serializer.is_valid():
            file_serializer.save()
            uploaded_file = file_serializer.instance.file
            file_path = uploaded_file.path

            try:
                # Charger et traiter le fichier comme dans FileUploadView
                if uploaded_file.name.endswith('.csv'):
                    data = pd.read_csv(file_path)
                elif uploaded_file.name.endswith(('.xls', '.xlsx')):
                    data = pd.read_excel(file_path)
                else:
                    return Response({"error": "Format de fichier non supporté."}, status=status.HTTP_400_BAD_REQUEST)

                if 'commentaire' not in data.columns:
                    return Response({"error": "La colonne 'commentaire' est manquante."}, status=status.HTTP_400_BAD_REQUEST)

                commentaires = data['commentaire'].astype(str)
                reponse = sentiment_analyser(model, vector, commentaires)

                total = len(reponse)
                positive_count = reponse.count('positif')
                negative_count = reponse.count('négatif')
                neutral_count = reponse.count('neutre')

                sentiment_results = {
                    
                    'Positive': positive_count,
                    'Negative': negative_count,
                    'Neutral': neutral_count
                }

                # Logique de recommandation basée sur les résultats de sentiment
                recommendation = self.get_recommendation(sentiment_results)

                recommendation_template = """
                Sur la base des résultats d'analyse des sentiments :

                - Nombre de retours positifs : {positive_count}
                - Nombre de retours négatifs : {negative_count}
                - Nombre de retours neutres : {neutral_count}

                Recommandation : {recommendation}
                """

                formatted_recommendation = recommendation_template.format(
                    positive_count=positive_count,
                    negative_count=negative_count,
                    neutral_count=neutral_count,
                    recommendation=recommendation
                )


                return Response([{
                    'sentiment_analysis': sentiment_results,
                    'recommendation': formatted_recommendation,
                    'topic':  'Produit cosmetiques'
                }])

            except Exception as e:
                return Response({"error": str(e)}, status=status.HTTP_400_BAD_REQUEST)
        else:
            return Response(file_serializer.errors, status=status.HTTP_400_BAD_REQUEST)


    def get_recommendation(self, sentiment_results):
        """
        Fournit une recommandation basée sur les résultats d'analyse des sentiments.

        :param sentiment_results: Dictionnaire avec les résultats de l'analyse des sentiments
        :return: Une recommandation sous forme de chaîne
        """
        positive = sentiment_results.get('Positive', 0)
        negative = sentiment_results.get('Negative', 0)
        neutral = sentiment_results.get('Neutral', 0)
        
        # Vérifier si toutes les valeurs sont nulles pour éviter des erreurs de division
        if positive == 0 and negative == 0 and neutral == 0:
            return "Aucun retour disponible pour générer une recommandation."

        # Tester les différentes combinaisons possibles
        if positive > negative and positive > neutral:
            return "Les retours sont très positifs. Continuez sur cette lancée !"
        elif negative > positive and negative > neutral:
            return "Attention, beaucoup de retours négatifs. Des améliorations sont nécessaires."
        elif neutral > positive and neutral > negative:
            return "Les avis sont neutres. Cherchez à susciter plus d'engagement positif."
        elif positive == negative and positive > neutral:
            return "Les avis sont partagés entre positifs et négatifs. Cherchez à comprendre les points de friction."
        elif positive == neutral and positive > negative:
            return "Les avis sont partagés entre positifs et neutres. Continuez à maintenir un bon niveau de satisfaction."
        elif negative == neutral and negative > positive:
            return "Les avis sont partagés entre négatifs et neutres. Travaillez sur les aspects négatifs identifiés."
        elif positive == negative == neutral:
            return "Les avis sont équilibrés entre positifs, négatifs et neutres. Il y a du potentiel d'amélioration."
        else:
            return "Les avis sont mitigés. Il y a du potentiel d'amélioration."

