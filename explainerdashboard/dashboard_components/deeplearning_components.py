__all__ = [
    "TextClassificationComponent",
    "TextGenerationComponent",
    "ImageClassificationComponent",
    "ImageSegmentationComponent",
    "ObjectDetectionComponent",
    "DeepLearningPredictionComponent",
]

import numpy as np
import pandas as pd
import base64
from io import BytesIO

import dash
from dash import html, dcc, Input, Output, State
from dash.exceptions import PreventUpdate
import dash_bootstrap_components as dbc

import plotly.graph_objs as go
import plotly.express as px

from ..dashboard_methods import *
from .. import to_html


class TextClassificationComponent(ExplainerComponent):
    """Component for text classification explanations with multiple methods"""
    
    _state_props = dict(
        text=("text-input-", "value"),
        method=("explanation-method-", "value"),
        target_class=("target-class-", "value"),
    )
    
    def __init__(
        self,
        explainer,
        title="Text Classification Explainer",
        name=None,
        subtitle="Explain text classification predictions",
        hide_title=False,
        hide_subtitle=False,
        hide_method_selector=False,
        hide_class_selector=False,
        method="lime",
        text=None,
        target_class=None,
        description=None,
        **kwargs,
    ):
        """Text Classification Explanation Component
        
        Args:
            explainer: Deep learning text classification explainer
            title (str): Title of the component
            name (str): Unique component name
            subtitle (str): Component subtitle  
            hide_title (bool): Hide title
            hide_subtitle (bool): Hide subtitle
            hide_method_selector (bool): Hide explanation method selector
            hide_class_selector (bool): Hide target class selector
            method (str): Initial explanation method ('lime', 'shap', 'attention', 'integrated_gradients')
            text (str): Initial text to explain
            target_class (int): Initial target class
            description (str): Tooltip description
        """
        super().__init__(explainer, title, name)
        
        self.method = method
        self.text = text or "This is a sample text for classification."
        self.target_class = target_class
        
        if self.description is None:
            self.description = """
            Explain text classification predictions using multiple methods:
            - LIME: Word-level importance
            - SHAP: Token-level SHAP values
            - Attention: Model attention weights
            - Integrated Gradients: Gradient-based attribution
            """
    
    def layout(self):
        return dbc.Card([
            make_hideable(
                dbc.CardHeader([
                    html.H3(self.title, id=f"text-class-title-{self.name}"),
                    dbc.Tooltip(self.description, target=f"text-class-title-{self.name}"),
                ]),
                hide=self.hide_title
            ),
            dbc.CardBody([
                make_hideable(
                    html.H5(self.subtitle),
                    hide=self.hide_subtitle
                ),
                dbc.Row([
                    dbc.Col([
                        dbc.Label("Input Text:"),
                        dbc.Textarea(
                            id=f"text-input-{self.name}",
                            value=self.text,
                            style={'height': '100px'},
                            placeholder="Enter text to explain..."
                        ),
                    ], md=12),
                ], className="mb-3"),
                dbc.Row([
                    make_hideable(
                        dbc.Col([
                            dbc.Label("Explanation Method:"),
                            dcc.Dropdown(
                                id=f"explanation-method-{self.name}",
                                options=[
                                    {'label': 'LIME', 'value': 'lime'},
                                    {'label': 'SHAP', 'value': 'shap'},
                                    {'label': 'Attention Weights', 'value': 'attention'},
                                    {'label': 'Integrated Gradients', 'value': 'integrated_gradients'},
                                    {'label': 'Embedding', 'value': 'embedding'},
                                ],
                                value=self.method,
                            ),
                        ], md=6),
                        hide=self.hide_method_selector
                    ),
                    make_hideable(
                        dbc.Col([
                            dbc.Label("Target Class:"),
                            dcc.Dropdown(
                                id=f"target-class-{self.name}",
                                options=[
                                    {'label': class_name, 'value': i}
                                    for i, class_name in enumerate(getattr(self.explainer, 'class_names', []))
                                ] if hasattr(self.explainer, 'class_names') and self.explainer.class_names else [
                                    {'label': 'Predicted Class', 'value': None}
                                ],
                                value=self.target_class,
                                placeholder="Predicted class"
                            ),
                        ], md=6),
                        hide=self.hide_class_selector
                    ),
                ], className="mb-3"),
                dbc.Row([
                    dbc.Col([
                        dbc.Button(
                            "Generate Explanation",
                            id=f"explain-button-{self.name}",
                            color="primary",
                            className="mb-3"
                        ),
                    ])
                ]),
                dbc.Row([
                    dbc.Col([
                        html.Div(id=f"prediction-output-{self.name}", className="mb-3"),
                    ])
                ]),
                dbc.Row([
                    dbc.Col([
                        dcc.Loading(
                            dcc.Graph(
                                id=f"explanation-plot-{self.name}",
                                config={'displayModeBar': False}
                            )
                        )
                    ])
                ])
            ])
        ])
    
    def component_callbacks(self, app):
        @app.callback(
            [Output(f"explanation-plot-{self.name}", "figure"),
             Output(f"prediction-output-{self.name}", "children")],
            [Input(f"explain-button-{self.name}", "n_clicks")],
            [State(f"text-input-{self.name}", "value"),
             State(f"explanation-method-{self.name}", "value"),
             State(f"target-class-{self.name}", "value")]
        )
        def update_explanation(n_clicks, text, method, target_class):
            if n_clicks is None or text is None or text.strip() == "":
                raise PreventUpdate
            
            try:
                # Get prediction
                pred = self.explainer.predict(text)
                pred_class = np.argmax(pred[0])
                
                # Display prediction
                class_names = getattr(self.explainer, 'class_names', None)
                if class_names:
                    pred_text = f"Predicted: {class_names[pred_class]} ({pred[0][pred_class]:.2%})"
                else:
                    pred_text = f"Predicted Class: {pred_class} ({pred[0][pred_class]:.2%})"
                
                prediction_display = dbc.Alert([
                    html.H5("Prediction:", className="mb-2"),
                    html.P(pred_text),
                    html.P("Probabilities: " + ", ".join([
                        f"{class_names[i] if class_names else f'Class {i}'}: {p:.2%}"
                        for i, p in enumerate(pred[0])
                    ]))
                ], color="info")
                
                # Generate explanation
                explanation = self.explainer.explain(
                    text, 
                    method=method,
                    target_class=target_class
                )
                
                # Create visualization based on method
                fig = self._create_explanation_figure(explanation, method)
                
                return fig, prediction_display
                
            except Exception as e:
                error_msg = dbc.Alert(
                    f"Error generating explanation: {str(e)}",
                    color="danger"
                )
                return go.Figure(), error_msg
    
    def _create_explanation_figure(self, explanation, method):
        """Create Plotly figure based on explanation method"""
        
        if method == "lime":
            # LIME word importance visualization
            word_importances = explanation.get('word_importances', {})
            if not word_importances:
                return go.Figure().add_annotation(text="No importances available")
            
            words = list(word_importances.keys())
            importances = list(word_importances.values())
            
            # Sort by absolute importance
            sorted_pairs = sorted(zip(words, importances), key=lambda x: abs(x[1]), reverse=True)
            words, importances = zip(*sorted_pairs[:20])  # Top 20
            
            colors = ['red' if imp < 0 else 'green' for imp in importances]
            
            fig = go.Figure(go.Bar(
                x=importances,
                y=words,
                orientation='h',
                marker=dict(color=colors),
                text=[f"{imp:.3f}" for imp in importances],
                textposition='auto'
            ))
            
            fig.update_layout(
                title="LIME Word Importances",
                xaxis_title="Importance",
                yaxis_title="Words",
                height=max(400, len(words) * 25),
                showlegend=False,
                template="plotly_white"
            )
            
        elif method == "shap":
            # SHAP token importance
            tokens = explanation.get('tokens', [])
            shap_values = explanation.get('shap_values', [])
            
            if len(tokens) == 0 or len(shap_values) == 0:
                return go.Figure().add_annotation(text="No SHAP values available")
            
            # Limit to reasonable number of tokens
            max_tokens = 50
            if len(tokens) > max_tokens:
                tokens = tokens[:max_tokens]
                shap_values = shap_values[:max_tokens]
            
            colors = ['red' if val < 0 else 'green' for val in shap_values]
            
            fig = go.Figure(go.Bar(
                x=shap_values,
                y=tokens,
                orientation='h',
                marker=dict(color=colors),
                text=[f"{val:.3f}" for val in shap_values],
                textposition='auto'
            ))
            
            fig.update_layout(
                title="SHAP Token Values",
                xaxis_title="SHAP Value",
                yaxis_title="Tokens",
                height=max(400, len(tokens) * 15),
                showlegend=False,
                template="plotly_white"
            )
            
        elif method == "attention":
            # Attention weights visualization
            tokens = explanation.get('tokens', [])
            attention_weights = explanation.get('attention_weights', [])
            
            if len(tokens) == 0 or len(attention_weights) == 0:
                return go.Figure().add_annotation(text="No attention weights available")
            
            # Average attention across all tokens
            max_tokens = 50
            if len(tokens) > max_tokens:
                tokens = tokens[:max_tokens]
                attention_weights = attention_weights[:max_tokens]
            
            fig = go.Figure(go.Bar(
                x=attention_weights,
                y=tokens,
                orientation='h',
                marker=dict(color=attention_weights, colorscale='Viridis'),
                text=[f"{w:.3f}" for w in attention_weights],
                textposition='auto'
            ))
            
            fig.update_layout(
                title="Attention Weights",
                xaxis_title="Attention Weight",
                yaxis_title="Tokens",
                height=max(400, len(tokens) * 15),
                showlegend=False,
                template="plotly_white"
            )
            
        elif method == "integrated_gradients":
            # Integrated Gradients attribution
            tokens = explanation.get('tokens', [])
            attributions = explanation.get('attributions', [])
            
            if len(tokens) == 0 or len(attributions) == 0:
                return go.Figure().add_annotation(text="No attributions available")
            
            max_tokens = 50
            if len(tokens) > max_tokens:
                tokens = tokens[:max_tokens]
                attributions = attributions[:max_tokens]
            
            colors = ['red' if attr < 0 else 'green' for attr in attributions]
            
            fig = go.Figure(go.Bar(
                x=attributions,
                y=tokens,
                orientation='h',
                marker=dict(color=colors),
                text=[f"{attr:.3f}" for attr in attributions],
                textposition='auto'
            ))
            
            fig.update_layout(
                title="Integrated Gradients Attribution",
                xaxis_title="Attribution",
                yaxis_title="Tokens",
                height=max(400, len(tokens) * 15),
                showlegend=False,
                template="plotly_white"
            )
        elif method == "embedding":
            # Embedding visualization
            embedding = explanation.get('embedding', [])
            if len(embedding) == 0:
                return go.Figure().add_annotation(text="No embedding available")
                
            # Simple bar chart of embedding values
            fig = go.Figure(go.Bar(
                y=embedding,
                marker=dict(color=embedding, colorscale='Viridis'),
            ))
            
            fig.update_layout(
                title=f"Embedding Vector (Size: {len(embedding)})",
                xaxis_title="Dimension",
                yaxis_title="Value",
                height=400,
                template="plotly_white"
            )
        else:
            fig = go.Figure().add_annotation(text=f"Unknown method: {method}")
        
        return fig


class ImageClassificationComponent(ExplainerComponent):
    """Component for image classification explanations"""
    
    _state_props = dict(
        method=("img-explanation-method-", "value"),
        target_class=("img-target-class-", "value"),
    )
    
    def __init__(
        self,
        explainer,
        title="Image Classification Explainer",
        name=None,
        subtitle="Explain image classification predictions",
        hide_title=False,
        hide_subtitle=False,
        hide_method_selector=False,
        hide_class_selector=False,
        method="gradcam",
        target_class=None,
        description=None,
        **kwargs,
    ):
        """Image Classification Explanation Component
        
        Args:
            explainer: Deep learning image classification explainer
            title (str): Title of the component
            name (str): Unique component name
            subtitle (str): Component subtitle
            hide_title (bool): Hide title
            hide_subtitle (bool): Hide subtitle
            hide_method_selector (bool): Hide explanation method selector
            hide_class_selector (bool): Hide target class selector
            method (str): Initial explanation method
            target_class (int): Initial target class
            description (str): Tooltip description
        """
        super().__init__(explainer, title, name)
        
        self.method = method
        self.target_class = target_class
        
        if self.description is None:
            self.description = """
            Explain image classification predictions using multiple methods:
            - Grad-CAM: Class activation maps
            - Saliency: Gradient-based saliency maps
            - Integrated Gradients: Path-based attribution
            - Occlusion: Occlusion sensitivity analysis
            """
    
    def layout(self):
        return dbc.Card([
            make_hideable(
                dbc.CardHeader([
                    html.H3(self.title, id=f"img-class-title-{self.name}"),
                    dbc.Tooltip(self.description, target=f"img-class-title-{self.name}"),
                ]),
                hide=self.hide_title
            ),
            dbc.CardBody([
                make_hideable(
                    html.H5(self.subtitle),
                    hide=self.hide_subtitle
                ),
                dbc.Row([
                    dbc.Col([
                        dbc.Label("Upload Image:"),
                        dcc.Upload(
                            id=f"image-upload-{self.name}",
                            children=html.Div([
                                'Drag and Drop or ',
                                html.A('Select an Image')
                            ]),
                            style={
                                'width': '100%',
                                'height': '60px',
                                'lineHeight': '60px',
                                'borderWidth': '1px',
                                'borderStyle': 'dashed',
                                'borderRadius': '5px',
                                'textAlign': 'center',
                                'margin': '10px'
                            },
                            multiple=False
                        ),
                    ], md=12),
                ], className="mb-3"),
                dbc.Row([
                    make_hideable(
                        dbc.Col([
                            dbc.Label("Explanation Method:"),
                            dcc.Dropdown(
                                id=f"img-explanation-method-{self.name}",
                                options=[
                                    {'label': 'Grad-CAM', 'value': 'gradcam'},
                                    {'label': 'Saliency Map', 'value': 'saliency'},
                                    {'label': 'Integrated Gradients', 'value': 'integrated_gradients'},
                                    {'label': 'Occlusion', 'value': 'occlusion'},
                                    {'label': 'LIME', 'value': 'lime'},
                                    {'label': 'Feature Maps', 'value': 'feature_maps'},
                                ],
                                value=self.method,
                            ),
                        ], md=6),
                        hide=self.hide_method_selector
                    ),
                    make_hideable(
                        dbc.Col([
                            dbc.Label("Target Class:"),
                            dcc.Dropdown(
                                id=f"img-target-class-{self.name}",
                                options=[
                                    {'label': class_name, 'value': i}
                                    for i, class_name in enumerate(getattr(self.explainer, 'class_names', []))
                                ] if hasattr(self.explainer, 'class_names') and self.explainer.class_names else [
                                    {'label': 'Predicted Class', 'value': None}
                                ],
                                value=self.target_class,
                                placeholder="Predicted class"
                            ),
                        ], md=6),
                        hide=self.hide_class_selector
                    ),
                ], className="mb-3"),
                dbc.Row([
                    dbc.Col([
                        html.Div(id=f"img-prediction-output-{self.name}", className="mb-3"),
                    ])
                ]),
                dbc.Row([
                    dbc.Col([
                        dcc.Loading(
                            html.Div(id=f"img-display-{self.name}")
                        )
                    ], md=6),
                    dbc.Col([
                        dcc.Loading(
                            dcc.Graph(
                                id=f"img-explanation-plot-{self.name}",
                                config={'displayModeBar': False}
                            )
                        )
                    ], md=6),
                ])
            ])
        ])
    
    def component_callbacks(self, app):
        @app.callback(
            [Output(f"img-explanation-plot-{self.name}", "figure"),
             Output(f"img-prediction-output-{self.name}", "children"),
             Output(f"img-display-{self.name}", "children")],
            [Input(f"image-upload-{self.name}", "contents"),
             Input(f"img-explanation-method-{self.name}", "value"),
             Input(f"img-target-class-{self.name}", "value")]
        )
        def update_image_explanation(contents, method, target_class):
            if contents is None:
                raise PreventUpdate
            
            try:
                # Decode image
                content_type, content_string = contents.split(',')
                decoded = base64.b64decode(content_string)
                
                # Load image with PIL
                try:
                    from PIL import Image
                    image = Image.open(BytesIO(decoded))
                    image_array = np.array(image)
                except ImportError:
                    return go.Figure(), dbc.Alert("PIL not installed", color="danger"), html.Div()
                
                # Get prediction
                pred = self.explainer.predict(image_array)
                pred_class = np.argmax(pred[0])
                
                # Display prediction
                class_names = getattr(self.explainer, 'class_names', None)
                if class_names and pred_class < len(class_names):
                    pred_text = f"Predicted: {class_names[pred_class]} ({pred[0][pred_class]:.2%})"
                else:
                    pred_text = f"Predicted Class: {pred_class} ({pred[0][pred_class]:.2%})"
                
                # Show top 5 predictions
                top5_idx = np.argsort(pred[0])[-5:][::-1]
                top5_text = "Top 5 predictions:\n" + "\n".join([
                    f"{i+1}. {class_names[idx] if class_names and idx < len(class_names) else f'Class {idx}'}: {pred[0][idx]:.2%}"
                    for i, idx in enumerate(top5_idx)
                ])
                
                prediction_display = dbc.Alert([
                    html.H5("Prediction:", className="mb-2"),
                    html.P(pred_text),
                    html.Pre(top5_text, style={'fontSize': '0.9em'})
                ], color="info")
                
                # Display original image
                image_display = html.Img(
                    src=contents,
                    style={'width': '100%', 'height': 'auto'}
                )
                
                # Generate explanation
                explanation = self.explainer.explain(
                    image_array,
                    method=method,
                    target_class=target_class
                )
                
                # Create visualization
                fig = self._create_image_explanation_figure(explanation, method, image_array)
                
                return fig, prediction_display, image_display
                
            except Exception as e:
                error_msg = dbc.Alert(
                    f"Error: {str(e)}",
                    color="danger"
                )
                return go.Figure(), error_msg, html.Div()
    
    def _create_image_explanation_figure(self, explanation, method, original_image):
        """Create Plotly figure for image explanation"""
        
        if method == "gradcam":
            heatmap = explanation.get('heatmap', None)
            if heatmap is None:
                return go.Figure().add_annotation(text="No heatmap available")
            
            fig = go.Figure(data=go.Heatmap(
                z=heatmap,
                colorscale='Jet',
                showscale=True
            ))
            
            fig.update_layout(
                title="Grad-CAM Heatmap",
                xaxis=dict(showticklabels=False),
                yaxis=dict(showticklabels=False),
                height=400,
                template="plotly_white"
            )
            
        elif method == "saliency":
            saliency_map = explanation.get('saliency_map', None)
            if saliency_map is None:
                return go.Figure().add_annotation(text="No saliency map available")
            
            # Convert to grayscale if needed
            if len(saliency_map.shape) == 3:
                saliency_map = np.mean(np.abs(saliency_map), axis=2)
            else:
                saliency_map = np.abs(saliency_map)
            
            fig = go.Figure(data=go.Heatmap(
                z=saliency_map,
                colorscale='Hot',
                showscale=True
            ))
            
            fig.update_layout(
                title="Saliency Map",
                xaxis=dict(showticklabels=False),
                yaxis=dict(showticklabels=False),
                height=400,
                template="plotly_white"
            )
            
        elif method == "integrated_gradients":
            attributions = explanation.get('attributions', None)
            if attributions is None:
                return go.Figure().add_annotation(text="No attributions available")
            
            # Convert to grayscale
            if len(attributions.shape) == 3:
                attributions = np.mean(np.abs(attributions), axis=2)
            else:
                attributions = np.abs(attributions)
            
            fig = go.Figure(data=go.Heatmap(
                z=attributions,
                colorscale='Viridis',
                showscale=True
            ))
            
            fig.update_layout(
                title="Integrated Gradients Attribution",
                xaxis=dict(showticklabels=False),
                yaxis=dict(showticklabels=False),
                height=400,
                template="plotly_white"
            )
            
        elif method == "occlusion":
            occlusion_map = explanation.get('occlusion_map', None)
            if occlusion_map is None:
                return go.Figure().add_annotation(text="No occlusion map available")
            
            if len(occlusion_map.shape) == 3:
                occlusion_map = np.mean(np.abs(occlusion_map), axis=2)
            
            fig = go.Figure(data=go.Heatmap(
                z=occlusion_map,
                colorscale='RdBu_r',
                showscale=True
            ))
            
            fig.update_layout(
                title="Occlusion Sensitivity",
                xaxis=dict(showticklabels=False),
                yaxis=dict(showticklabels=False),
                height=400,
                template="plotly_white"
            )
        elif method == "lime":
            lime_explanation = explanation.get('lime_explanation', None)
            if lime_explanation is None:
                return go.Figure().add_annotation(text="No LIME explanation available")
                
            # Get image and mask for top label
            temp, mask = lime_explanation.get_image_and_mask(
                explanation['predicted_class'],
                positive_only=False,
                num_features=5,
                hide_rest=False
            )
            
            # Create boundaries
            from skimage.segmentation import mark_boundaries
            img_boundry = mark_boundaries(temp / 2 + 0.5, mask)
            
            fig = px.imshow(img_boundry)
            
            fig.update_layout(
                title="LIME Explanation (Top 5 Superpixels)",
                xaxis=dict(showticklabels=False),
                yaxis=dict(showticklabels=False),
                height=400,
                template="plotly_white"
            )
            
        elif method == "feature_maps":
            fmaps = explanation.get('feature_maps', None)
            if fmaps is None:
                return go.Figure().add_annotation(text="No feature maps available")
                
            # Visualize first 16 channels as a grid
            num_channels = min(16, fmaps.shape[0])
            rows = int(np.ceil(np.sqrt(num_channels)))
            cols = int(np.ceil(num_channels / rows))
            
            from plotly.subplots import make_subplots
            fig = make_subplots(rows=rows, cols=cols, subplot_titles=[f"Ch {i}" for i in range(num_channels)])
            
            for i in range(num_channels):
                row = i // cols + 1
                col = i % cols + 1
                
                fig.add_trace(
                    go.Heatmap(z=fmaps[i], showscale=False, colorscale='Viridis'),
                    row=row, col=col
                )
                
            fig.update_layout(
                title=f"Feature Maps (First {num_channels} Channels)",
                height=200 * rows,
                template="plotly_white"
            )
            
        else:
            fig = go.Figure().add_annotation(text=f"Unknown method: {method}")
        
        return fig


class TextGenerationComponent(ExplainerComponent):
    """Component for text generation explanations"""
    
    def __init__(
        self,
        explainer,
        title="Text Generation Explainer",
        name=None,
        subtitle="Explain text generation with attention",
        hide_title=False,
        hide_subtitle=False,
        description=None,
        **kwargs,
    ):
        super().__init__(explainer, title, name)
        
        if self.description is None:
            self.description = "Visualize attention patterns in text generation"
    
    def layout(self):
        return dbc.Card([
            make_hideable(
                dbc.CardHeader([
                    html.H3(self.title, id=f"text-gen-title-{self.name}"),
                    dbc.Tooltip(self.description, target=f"text-gen-title-{self.name}"),
                ]),
                hide=self.hide_title
            ),
            dbc.CardBody([
                make_hideable(html.H5(self.subtitle), hide=self.hide_subtitle),
                dbc.Row([
                    dbc.Col([
                        dbc.Label("Input Prompt:"),
                        dbc.Textarea(
                            id=f"prompt-input-{self.name}",
                            value="Once upon a time",
                            style={'height': '80px'},
                            placeholder="Enter prompt..."
                        ),
                    ], md=12),
                ], className="mb-3"),
                dbc.Row([
                    dbc.Col([
                        dbc.Button(
                            "Generate & Explain",
                            id=f"generate-button-{self.name}",
                            color="primary"
                        ),
                    ]),
                    dbc.Col([
                         dcc.Dropdown(
                            id=f"gen-method-{self.name}",
                            options=[
                                {'label': 'Attention', 'value': 'attention'},
                                {'label': 'Next Token Probs', 'value': 'next_token_probs'},
                            ],
                            value='attention',
                            clearable=False
                        ),
                    ])
                ], className="mb-3"),
                dbc.Row([
                    dbc.Col([
                        html.Div(id=f"generated-text-{self.name}", className="mb-3"),
                    ])
                ]),
                dbc.Row([
                    dbc.Col([
                        dcc.Loading(
                            html.Div(id=f"attention-viz-{self.name}")
                        )
                    ])
                ])
            ])
        ])
    
    def component_callbacks(self, app):
        @app.callback(
            [Output(f"generated-text-{self.name}", "children"),
             Output(f"attention-viz-{self.name}", "children")],
            [Input(f"generate-button-{self.name}", "n_clicks")],
            [State(f"prompt-input-{self.name}", "value"),
             State(f"gen-method-{self.name}", "value")]
        )
        def generate_and_explain(n_clicks, prompt, method):
            if n_clicks is None or not prompt:
                raise PreventUpdate
            
            try:
                # Generate text
                generated = self.explainer.predict(prompt, max_new_tokens=50)
                
                # Get explanation
                explanation = self.explainer.explain(prompt, method=method)
                
                generated_display = dbc.Alert([
                    html.H5("Generated Text:", className="mb-2"),
                    html.P(generated)
                ], color="success")
                
                # Visualization based on method
                if method == "attention":
                    viz = html.Div([
                        html.H5("Attention Analysis:"),
                        html.P(f"Tokens: {len(explanation.get('tokens', []))}"),
                        html.P("Attention patterns computed successfully")
                    ])
                elif method == "next_token_probs":
                    top_tokens = explanation.get('top_tokens', [])
                    top_probs = explanation.get('top_probs', [])
                    
                    fig = go.Figure(go.Bar(
                        x=top_probs,
                        y=top_tokens,
                        orientation='h'
                    ))
                    fig.update_layout(
                        title="Next Token Probabilities",
                        xaxis_title="Probability",
                        yaxis_title="Token",
                        yaxis=dict(autorange="reversed")
                    )
                    viz = dcc.Graph(figure=fig)
                else:
                    viz = html.Div("Unknown method")
                
                return generated_display, viz
                
            except Exception as e:
                error = dbc.Alert(f"Error: {str(e)}", color="danger")
                return error, html.Div()


class ImageSegmentationComponent(ExplainerComponent):
    """Component for image segmentation explanations"""
    
    def __init__(
        self,
        explainer,
        title="Image Segmentation Explainer",
        name=None,
        subtitle="Explain image segmentation predictions",
        hide_title=False,
        hide_subtitle=False,
        description=None,
        **kwargs,
    ):
        super().__init__(explainer, title, name)
        
        if self.description is None:
            self.description = "Visualize segmentation masks and uncertainty"
    
    def layout(self):
        return dbc.Card([
            make_hideable(
                dbc.CardHeader([
                    html.H3(self.title, id=f"img-seg-title-{self.name}"),
                    dbc.Tooltip(self.description, target=f"img-seg-title-{self.name}"),
                ]),
                hide=self.hide_title
            ),
            dbc.CardBody([
                make_hideable(html.H5(self.subtitle), hide=self.hide_subtitle),
                dbc.Row([
                    dbc.Col([
                        dcc.Upload(
                            id=f"seg-image-upload-{self.name}",
                            children=html.Div(['Drag and Drop or ', html.A('Select Image')]),
                            style={
                                'width': '100%', 'height': '60px',
                                'lineHeight': '60px', 'borderWidth': '1px',
                                'borderStyle': 'dashed', 'borderRadius': '5px',
                                'textAlign': 'center'
                            },
                        ),
                    ])
                ], className="mb-3"),
                dbc.Row([
                    dbc.Col([
                        dcc.Loading(html.Div(id=f"seg-result-{self.name}"))
                    ])
                ])
            ])
        ])
    
    def component_callbacks(self, app):
        @app.callback(
            Output(f"seg-result-{self.name}", "children"),
            [Input(f"seg-image-upload-{self.name}", "contents")]
        )
        def segment_image(contents):
            if contents is None:
                raise PreventUpdate
            
            try:
                from PIL import Image
                content_type, content_string = contents.split(',')
                decoded = base64.b64decode(content_string)
                image = np.array(Image.open(BytesIO(decoded)))
                
                # Get segmentation
                seg_mask = self.explainer.predict(image)
                mask_display = np.argmax(seg_mask, axis=-1)
                
                # Create visualization
                fig = go.Figure(data=go.Heatmap(
                    z=mask_display,
                    colorscale='Viridis',
                    showscale=True
                ))
                
                fig.update_layout(
                    title="Segmentation Mask",
                    xaxis=dict(showticklabels=False),
                    yaxis=dict(showticklabels=False),
                    height=400
                )
                
                return dcc.Graph(figure=fig)
                
            except Exception as e:
                return dbc.Alert(f"Error: {str(e)}", color="danger")


class ObjectDetectionComponent(ExplainerComponent):
    """Component for object detection explanations"""
    
    def __init__(
        self,
        explainer,
        title="Object Detection Explainer",
        name=None,
        subtitle="Explain object detection predictions",
        hide_title=False,
        hide_subtitle=False,
        description=None,
        **kwargs,
    ):
        super().__init__(explainer, title, name)
        
        if self.description is None:
            self.description = "Visualize detected objects and bounding boxes"
    
    def layout(self):
        return dbc.Card([
            make_hideable(
                dbc.CardHeader([
                    html.H3(self.title, id=f"obj-det-title-{self.name}"),
                    dbc.Tooltip(self.description, target=f"obj-det-title-{self.name}"),
                ]),
                hide=self.hide_title
            ),
            dbc.CardBody([
                make_hideable(html.H5(self.subtitle), hide=self.hide_subtitle),
                dbc.Row([
                    dbc.Col([
                        dcc.Upload(
                            id=f"det-image-upload-{self.name}",
                            children=html.Div(['Drag and Drop or ', html.A('Select Image')]),
                            style={
                                'width': '100%', 'height': '60px',
                                'lineHeight': '60px', 'borderWidth': '1px',
                                'borderStyle': 'dashed', 'borderRadius': '5px',
                                'textAlign': 'center'
                            },
                        ),
                    ])
                ], className="mb-3"),
                dbc.Row([
                    dbc.Col([
                        dcc.Loading(html.Div(id=f"detection-result-{self.name}"))
                    ])
                ])
            ])
        ])
    
    def component_callbacks(self, app):
        @app.callback(
            Output(f"detection-result-{self.name}", "children"),
            [Input(f"det-image-upload-{self.name}", "contents")]
        )
        def detect_objects(contents):
            if contents is None:
                raise PreventUpdate
            
            try:
                from PIL import Image
                content_type, content_string = contents.split(',')
                decoded = base64.b64decode(content_string)
                image = np.array(Image.open(BytesIO(decoded)))
                
                # Get detections
                detections = self.explainer.predict(image)
                
                num_objects = len(detections['boxes'])
                
                # Create summary
                detection_summary = dbc.Alert([
                    html.H5(f"Detected {num_objects} objects"),
                    html.Ul([
                        html.Li(f"Object {i+1}: Score {score:.2%}")
                        for i, score in enumerate(detections['scores'][:10])  # Top 10
                    ])
                ], color="info")
                
                return detection_summary
                
            except Exception as e:
                return dbc.Alert(f"Error: {str(e)}", color="danger")


class DeepLearningPredictionComponent(ExplainerComponent):
    """Generic prediction component for deep learning models"""
    
    def __init__(
        self,
        explainer,
        title="Model Predictions",
        name=None,
        subtitle="View model predictions",
        hide_title=False,
        hide_subtitle=False,
        description=None,
        **kwargs,
    ):
        super().__init__(explainer, title, name)
        
        if self.description is None:
            self.description = "View predictions from the deep learning model"
    
    def layout(self):
        return dbc.Card([
            make_hideable(
                dbc.CardHeader([
                    html.H3(self.title),
                ]),
                hide=self.hide_title
            ),
            dbc.CardBody([
                make_hideable(html.H5(self.subtitle), hide=self.hide_subtitle),
                html.Div([
                    html.P(f"Model Type: {self.explainer.__class__.__name__}"),
                    html.P(f"Framework: {getattr(self.explainer, 'framework', 'Unknown').upper()}"),
                ])
            ])
        ])
