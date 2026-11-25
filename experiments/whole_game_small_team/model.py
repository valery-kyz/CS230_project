"""Small player encoder, minute-weighted pooling and shared team embeddings."""
import math
from numbers import Integral

import keras

from experiments.stints_shared_mlp.model import UnknownEmbeddingMask
from experiments.whole_game_player_vectors.model import MinutePool, TeamFeatures, HomeLogit
from experiments.whole_game_attention128.model import MinuteFeatures


def build_model(num_players, num_teams, max_players=15, feature_count=507, player_embedding_dim=8,
                team_embedding_dim=4, encoder_hidden_dim=16, state_dim=8,
                head_hidden_dim=16, head_second_dim=8, dropout=.3, kernel_l2=1e-4, embedding_l2=1e-6):
    dimensions = dict(num_players=num_players, num_teams=num_teams, max_players=max_players,
        feature_count=feature_count, player_embedding_dim=player_embedding_dim, team_embedding_dim=team_embedding_dim,
        encoder_hidden_dim=encoder_hidden_dim, state_dim=state_dim, head_hidden_dim=head_hidden_dim, head_second_dim=head_second_dim)
    if any(isinstance(v,bool) or not isinstance(v,Integral) or v < 1 for v in dimensions.values()):
        raise ValueError("Dimensions must be positive integers")
    if isinstance(dropout,bool) or not math.isfinite(dropout) or not 0 <= dropout < 1:
        raise ValueError("Invalid dropout")
    if any(isinstance(v,bool) or not math.isfinite(v) or v < 0 for v in (kernel_l2,embedding_l2)):
        raise ValueError("L2 penalties must be finite and nonnegative")
    inputs = {}
    for side in ("home","away"):
        inputs[f"{side}_stats"] = keras.Input((max_players,feature_count), name=f"{side}_stats")
        inputs[f"{side}_ids"] = keras.Input((max_players,),dtype="int32",name=f"{side}_ids")
        inputs[f"{side}_weights"] = keras.Input((max_players,),name=f"{side}_weights")
        inputs[f"{side}_team_id"] = keras.Input((1,),dtype="int32",name=f"{side}_team_id")
    player_embedding = keras.layers.Embedding(num_players,player_embedding_dim,
        embeddings_regularizer=keras.regularizers.L2(embedding_l2),name="player_embeddings")
    team_embedding = keras.layers.Embedding(num_teams,team_embedding_dim,
        embeddings_regularizer=keras.regularizers.L2(embedding_l2),name="team_embeddings")
    unknown = UnknownEmbeddingMask(name="unknown_identity_mask")
    features = MinuteFeatures(name="minute_features")
    encoder = keras.Sequential([keras.Input((max_players,feature_count+player_embedding_dim+1)),
        keras.layers.Dense(encoder_hidden_dim,activation="relu",kernel_regularizer=keras.regularizers.L2(kernel_l2)),
        keras.layers.Dense(state_dim,activation="relu",kernel_regularizer=keras.regularizers.L2(kernel_l2))],name="player_encoder")
    pool = MinutePool(name="minute_pool")
    contexts = {}
    for side in ("home","away"):
        identity = unknown([player_embedding(inputs[f"{side}_ids"]),inputs[f"{side}_ids"]])
        states = encoder(features([inputs[f"{side}_stats"],identity,inputs[f"{side}_weights"]]))
        pooled = pool([states,inputs[f"{side}_weights"]])
        team = unknown([team_embedding(inputs[f"{side}_team_id"]),inputs[f"{side}_team_id"]])
        team = keras.layers.Reshape((team_embedding_dim,),name=f"{side}_team_vector")(team)
        contexts[side] = keras.layers.Concatenate(name=f"{side}_context")([pooled,team])
    scorer = keras.Sequential([keras.Input((4*(state_dim+team_embedding_dim),)),
        keras.layers.Dense(head_hidden_dim,activation="relu",kernel_regularizer=keras.regularizers.L2(kernel_l2)),
        keras.layers.Dropout(dropout),
        keras.layers.Dense(head_second_dim,activation="relu",kernel_regularizer=keras.regularizers.L2(kernel_l2)),
        keras.layers.Dropout(dropout),
        keras.layers.Dense(1,kernel_regularizer=keras.regularizers.L2(kernel_l2))],name="outcome_head")
    pair = TeamFeatures(name="team_features")
    forward = scorer(pair([contexts["home"],contexts["away"]]))
    reverse = scorer(pair([contexts["away"],contexts["home"]]))
    logit = HomeLogit(name="home_logit")([forward,reverse])
    score = keras.layers.Activation("sigmoid",name="home_win_probability")(logit)
    return keras.Model(inputs,score,name="whole_game_small_player_team")
