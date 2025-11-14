#!/usr/bin/env python3
"""
Moteur de recommandation adapté à la structure existante
Génère des recommandations basées sur:
- Matching offre/demande
- Similarité de contenu
- Catégories populaires
"""

import os
import sys
from datetime import datetime
from supabase import create_client
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Configuration
SUPABASE_URL = os.environ.get('SUPABASE_URL')
SUPABASE_KEY = os.environ.get('SUPABASE_KEY')

if not SUPABASE_URL or not SUPABASE_KEY:
    print("❌ Variables d'environnement manquantes")
    sys.exit(1)

supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

class MarketplaceRecommender:
    
    def __init__(self):
        self.df_posts = None
        self.df_items = None
        self.df_profiles = None
        
    def load_data(self):
        """Charge les données depuis Supabase"""
        print("📥 Chargement des données...")
        
        try:
            # Charger les posts actifs avec leurs infos
            result = supabase.table("posts_enriched")\
                .select("*")\
                .eq('status', 'active')\
                .execute()
            self.df_posts = pd.DataFrame(result.data)
            
            # Charger les trash_items
            result = supabase.table("trash_items").select("*").execute()
            self.df_items = pd.DataFrame(result.data)
            
            # Charger les profils
            result = supabase.table("profiles").select("id, user_type").execute()
            self.df_profiles = pd.DataFrame(result.data)
            
            print(f"   ✅ Posts: {len(self.df_posts)}")
            print(f"   ✅ Items: {len(self.df_items)}")
            print(f"   ✅ Users: {len(self.df_profiles)}")
            
            # Préparer le texte pour matching
            if not self.df_posts.empty:
                self.df_posts['search_text'] = (
                    self.df_posts['title'].fillna('') + " " +
                    self.df_posts['description'].fillna('') + " " +
                    self.df_posts['category'].fillna('')
                ).str.lower()
            
        except Exception as e:
            print(f"❌ Erreur chargement: {e}")
            sys.exit(1)
    
    def get_user_type(self, user_id):
        """Détermine le type d'utilisateur"""
        if not self.df_profiles.empty:
            user = self.df_profiles[self.df_profiles['id'] == user_id]
            if not user.empty:
                return user.iloc[0]['user_type']
        
        # Fallback: déduire du type de posts
        user_posts = self.df_posts[self.df_posts['user_id'] == user_id]
        if not user_posts.empty:
            has_offers = (user_posts['type'] == 'offre').any()
            has_demands = (user_posts['type'] == 'demande').any()
            
            if has_demands and not has_offers:
                return 'entreprise'
            elif has_offers and not has_demands:
                return 'menage'
        
        return 'menage'  # Par défaut
    
    def recommend_matching_posts(self, user_id, user_type, top_n=10):
        """
        Recommande des posts correspondants:
        - Pour vendeurs (ménages): recommande des DEMANDES d'entreprises
        - Pour acheteurs (entreprises): recommande des OFFRES de vendeurs
        """
        recommendations = []
        
        # Posts de l'utilisateur
        user_posts = self.df_posts[self.df_posts['user_id'] == user_id]
        
        if user_posts.empty:
            return []
        
        # Déterminer quoi recommander
        if user_type in ['menage', 'commune', 'transporteur']:
            # Recommander des DEMANDES qui matchent leurs OFFRES
            user_offers = user_posts[user_posts['type'] == 'offre']
            target_posts = self.df_posts[
                (self.df_posts['type'] == 'demande') &
                (self.df_posts['user_id'] != user_id)
            ]
            rec_type = 'matching_demand'
        else:  # entreprise
            # Recommander des OFFRES qui matchent leurs DEMANDES
            user_demands = user_posts[user_posts['type'] == 'demande']
            target_posts = self.df_posts[
                (self.df_posts['type'] == 'offre') &
                (self.df_posts['user_id'] != user_id)
            ]
            rec_type = 'matching_offer'
            user_offers = user_demands
        
        if user_offers.empty or target_posts.empty:
            return []
        
        try:
            # Vectorisation TF-IDF
            vectorizer = TfidfVectorizer(max_features=50, min_df=1)
            
            # Vecteurs des posts utilisateur
            user_vectors = vectorizer.fit_transform(user_offers['search_text'])
            
            # Vecteurs des posts cibles
            target_vectors = vectorizer.transform(target_posts['search_text'])
            
            # Calculer similarité
            similarities = cosine_similarity(user_vectors, target_vectors)
            
            # Pour chaque post de l'utilisateur
            for i, user_post in user_offers.iterrows():
                scores = similarities[user_offers.index.get_loc(i)]
                top_indices = scores.argsort()[-top_n:][::-1]
                
                for idx in top_indices:
                    if scores[idx] > 0.05:  # Seuil minimum
                        target_post = target_posts.iloc[idx]
                        
                        recommendations.append({
                            'user_id': user_id,
                            'recommended_item_id': target_post.get('trash_item_id'),
                            'recommended_post_id': target_post['id'],
                            'similarity_score': float(scores[idx]),
                            'reason': rec_type,
                            'post_title': target_post['title']
                        })
            
            # Trier et limiter
            recommendations.sort(key=lambda x: x['similarity_score'], reverse=True)
            return recommendations[:top_n]
            
        except Exception as e:
            print(f"   ⚠️ Erreur matching: {e}")
            return []
    
    def recommend_popular_items(self, user_id, top_n=5):
        """Recommande les items/catégories populaires"""
        recommendations = []
        
        if self.df_posts.empty:
            return []
        
        # Calculer popularité par item
        item_popularity = self.df_posts.groupby('trash_item_id').agg({
            'views_count': 'sum',
            'id': 'count'
        }).rename(columns={'id': 'post_count'})
        
        item_popularity['popularity_score'] = (
            item_popularity['views_count'] * 0.7 + 
            item_popularity['post_count'] * 0.3
        )
        
        # Top items
        top_items = item_popularity.nlargest(top_n, 'popularity_score')
        
        for item_id, stats in top_items.iterrows():
            if pd.notna(item_id):
                # Trouver un post représentatif
                sample_post = self.df_posts[
                    self.df_posts['trash_item_id'] == item_id
                ].iloc[0]
                
                recommendations.append({
                    'user_id': user_id,
                    'recommended_item_id': item_id,
                    'recommended_post_id': sample_post['id'],
                    'similarity_score': float(stats['popularity_score'] / 100.0),
                    'reason': 'popular',
                    'post_title': sample_post['title']
                })
        
        return recommendations
    
    def recommend_by_category_preference(self, user_id, top_n=5):
        """Recommande basé sur les catégories préférées"""
        recommendations = []
        
        try:
            # Récupérer les préférences
            result = supabase.table("user_category_preferences")\
                .select("category, preference_score")\
                .eq('user_id', user_id)\
                .order('preference_score', desc=True)\
                .limit(3)\
                .execute()
            
            if not result.data:
                return []
            
            preferred_categories = [r['category'] for r in result.data]
            
            # Trouver des posts dans ces catégories
            for category in preferred_categories:
                cat_posts = self.df_posts[
                    (self.df_posts['category'] == category) &
                    (self.df_posts['user_id'] != user_id)
                ].head(2)
                
                for _, post in cat_posts.iterrows():
                    if pd.notna(post.get('trash_item_id')):
                        recommendations.append({
                            'user_id': user_id,
                            'recommended_item_id': post['trash_item_id'],
                            'recommended_post_id': post['id'],
                            'similarity_score': 0.8,
                            'reason': 'preferred_category',
                            'post_title': post['title']
                        })
        
        except Exception as e:
            print(f"   ⚠️ Erreur catégories préférées: {e}")
        
        return recommendations[:top_n]
    
    def save_recommendations(self, recommendations):
        """Sauvegarde dans la table 'recommendations'"""
        
        if not recommendations:
            return
        
        user_id = recommendations[0]['user_id']
        
        try:
            # Supprimer anciennes recommandations (> 7 jours)
            supabase.table("recommendations")\
                .delete()\
                .eq('user_id', user_id)\
                .execute()
            
            # Préparer les données pour insertion
            records_to_insert = []
            
            for rec in recommendations:
                # Vérifier que recommended_item_id existe
                if pd.notna(rec.get('recommended_item_id')):
                    records_to_insert.append({
                        'user_id': rec['user_id'],
                        'recommended_item_id': rec['recommended_item_id'],
                        'similarity_score': rec['similarity_score'],
                        'created_at': datetime.now().isoformat()
                    })
            
            if records_to_insert:
                # Insérer par batch de 50
                batch_size = 50
                for i in range(0, len(records_to_insert), batch_size):
                    batch = records_to_insert[i:i+batch_size]
                    supabase.table("recommendations").insert(batch).execute()
                
                print(f"   ✅ {len(records_to_insert)} recs pour {user_id[:8]}...")
            else:
                print(f"   ⚠️ Aucune rec valide pour {user_id[:8]}...")
            
        except Exception as e:
            print(f"   ❌ Erreur sauvegarde: {e}")
    
    def generate_for_user(self, user_id):
        """Génère toutes les recommandations pour un utilisateur"""
        
        all_recommendations = []
        
        # Déterminer le type d'utilisateur
        user_type = self.get_user_type(user_id)
        
        # 1. Matching posts (priorité haute)
        matching_recs = self.recommend_matching_posts(user_id, user_type, top_n=8)
        all_recommendations.extend(matching_recs)
        
        # 2. Catégories préférées
        category_recs = self.recommend_by_category_preference(user_id, top_n=3)
        all_recommendations.extend(category_recs)
        
        # 3. Items populaires
        popular_recs = self.recommend_popular_items(user_id, top_n=4)
        all_recommendations.extend(popular_recs)
        
        # Dédupliquer par recommended_item_id
        seen_items = set()
        unique_recs = []
        
        for rec in all_recommendations:
            item_id = rec.get('recommended_item_id')
            if item_id and item_id not in seen_items:
                seen_items.add(item_id)
                unique_recs.append(rec)
        
        # Limiter à 15 recommandations max
        return unique_recs[:15]
    
    def generate_all(self):
        """Génère pour tous les utilisateurs actifs"""
        
        if self.df_posts.empty:
            print("⚠️ Aucun post disponible")
            return
        
        # Utilisateurs uniques ayant des posts
        active_users = self.df_posts['user_id'].unique()
        
        print(f"\n👥 Génération pour {len(active_users)} utilisateurs...\n")
        
        success_count = 0
        
        for i, user_id in enumerate(active_users, 1):
            print(f"[{i}/{len(active_users)}] User {user_id[:8]}...", end=" ")
            
            recommendations = self.generate_for_user(user_id)
            
            if recommendations:
                self.save_recommendations(recommendations)
                success_count += 1
            else:
                print("Aucune recommandation")
        
        print(f"\n✅ Terminé! {success_count}/{len(active_users)} utilisateurs")

def main():
    print("="*60)
    print("🤖 GÉNÉRATION DES RECOMMANDATIONS")
    print("="*60)
    print(f"📅 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    try:
        recommender = MarketplaceRecommender()
        recommender.load_data()
        recommender.generate_all()
        
        print("\n" + "="*60)
        print("🎉 SUCCÈS!")
        print("="*60)
        
    except Exception as e:
        print(f"\n❌ ERREUR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()