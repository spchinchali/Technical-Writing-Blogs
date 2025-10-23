# How to Specify a Machine-Learning Training Experiment  
*By Sandeep Chinchali*

## Objective  
**Instruction:** Begin by clearly stating the goal of the experiment — what you intend to predict, and why.  
**Running example:** In this experiment we aim to predict the sale price of a residential property by integrating both tabular features (such as square-feet, location, bedroom/bathroom counts, pool indicator) and multi-modal inputs (an exterior image and a textual description from the listing). The motivation is to build a model that mimics how a teacher uses rich information to assess value, and the student model will learn from these inputs.

## Inputs  
**Instruction:** List each input variable explicitly. For each variable include: Variable Name, Description, Range, whether it is Normalized, the Normalized Range (if applicable), and whether the variable is Continuous or Categorical.  
**Running example:**  
| Variable Name      | Description                                      | Range                            | Normalized? | Normalized Range         | Continuous / Categorical |
|---------------------|--------------------------------------------------|----------------------------------|-------------|---------------------------|--------------------------|
| sqft               | Living area in square feet                       | 300 – 10,000                     | Yes         | 0 – 1 (min/max scaling)    | Continuous               |
| location_lat       | Latitude of property location                    | 25.0 – 49.0                      | Yes         | 0 – 1                     | Continuous               |
| location_long      | Longitude of property location                   | –124.0 – –67.0                   | Yes         | 0 – 1                     | Continuous               |
| urban_rural        | Indicator variable: 1 = urban, 0 = rural        | {0,1}                            | No          | {0,1}                    | Categorical              |
| has_pool           | Indicator variable: 1 = pool present, 0 = none  | {0,1}                            | No          | {0,1}                    | Categorical              |
| num_bedrooms       | Number of bedrooms                               | 1 – 10                           | Yes         | 0 – 1                     | Continuous               |
| num_bathrooms      | Number of bathrooms                              | 1 – 8                            | Yes         | 0 – 1                     | Continuous               |
| image_embedding    | Vector embedding extracted from exterior image   | ℝ¹²⁸ real-valued                 | Yes         | Each dimension scaled to 0-1 | Continuous            |
| text_embedding     | Vector embedding extracted from listing text     | ℝ¹²⁸ real-valued                 | Yes         | Each dimension scaled to 0-1 | Continuous            |

## Outputs  
**Instruction:** Define what the model will predict: give the variable name, the range of the variable, whether it is normalized, and whether it is continuous or categorical.  
**Running example:**  
- Variable Name: *price*  
- Description: Sale price of the property in USD  
- Range: \$50,000 – \$10,000,000  
- Normalized? Yes — we divide by \$10,000,000 to map into [0-1]  
- Continuous or Categorical: Continuous  

## Supervised vs. Unsupervised  
**Instruction:** State whether the learning problem is supervised or unsupervised, and provide justification.  
**Running example:** This is a **supervised learning** problem because for each input we provide a corresponding ground-truth label (the property sale price). We are explicitly learning the mapping _inputs → price_. It is not unsupervised, since we do not solely rely on unlabeled data to find latent structure.

## Ground-Truth Labels  
**Instruction:** Describe the ground-truth variable(s). Provide a concrete example of an (x, y) pair, where _x_ is the feature vector and _y_ is the target.  
**Running example:**  
- Ground-truth variable: `price` (normalized as described above).  
- Example (x, y) pair:  
  - x = { sqft = 2,500 (norm ≈ 0.24), location_lat = 37.77 (norm ≈ 0.65), location_long = –122.42 (norm ≈ 0.18), urban_rural = 1, has_pool = 1, num_bedrooms = 4 (norm ≈ 0.30), num_bathrooms = 3 (norm ≈ 0.33), image_embedding = [0.12, 0.88, …], text_embedding = [0.45, 0.67, …] }  
  - y = price = \$1,200,000 (norm ≈ 0.12)  

## Data  
**Instruction:** Describe the dataset partitions, specifying sizes for training, validation, and test splits. State whether stratification is used or whether sampling is random. Indicate if you sometimes use only a fraction of the data for quick launches. Provide a table of split sizes.  
**Running example:**  
We partition the dataset into training, validation and test sets with stratification by `urban_rural` and price quantile to ensure representative mixes of urban/rural and high/low priced homes.

| Split       | Sample Size | Stratification Details                             |
|-------------|-------------|---------------------------------------------------|
| Training    | 70,000      | Stratified by urban_rural & price quantile        |
| Validation  | 15,000      | Same strata proportions                            |
| Test        | 15,000      | Same strata proportions                            |

We make use of the full dataset (~100,000 examples) for main experiments. For rapid prototyping we may utilise a 5% subsample (~5,000 examples: 3,500 train / 750 val / 750 test).

## Model Architecture  
**Instruction:** Specify the model class(es). Provide a baseline interpretable model and a more complex deep model. For each: give the model class, base model type, architecture description, approximate parameter size, and interpretability approach. Justify why you picked them.  
**Running example:**  
- **Baseline model:**  
  - Model Class: Random Forest regression  
  - Base Model Type: Ensemble of decision trees  
  - Architecture Description: Uses only the tabular continuous and categorical features (no embeddings). We set 100 trees with maximum depth of 10.  
  - Approximate Size: Thousands of parameters  
  - Interpretability Method: Feature-importance scores highlighting which features (e.g., sqft, location) drive the prediction.  
  - Justification: The baseline is straightforward, fast to train, and interpretable — suitable for establishing a reference performance.

- **Deep model (DNN):**  
  - Model Class: Multi-modal neural network  
  - Base Model Type: Pre-trained CLIP image and text encoders feed embeddings; these embeddings are concatenated with tabular inputs and passed through dense layers.  
  - Architecture Description: Freeze or lightly fine-tune the embedding encoders; then feed concatenated vector into three fully-connected layers sized [512 → 256 → 1] with ReLU activations and dropout.  
  - Approximate Size: Millions of parameters  
  - Interpretability Method: Application of SHAP or LIME to the dense layers to derive feature contribution approximations.  
  - Justification: The DNN incorporates richer modality information (image + text) beyond the tabular baseline, thereby potentially improving predictive accuracy.

## Loss Function  
**Instruction:** Specify the loss function used for training. Explain the choice. If there are auxiliary tracked metrics (absolute or relative error), describe them and explain why they matter.  
**Running example:**  
We use **Mean Squared Error (MSE)** as the principal training loss since we are predicting a continuous output. Additionally, we track **Mean Absolute Error (MAE)** and **Mean Absolute Percentage Error (MAPE)** to capture both the absolute error magnitude and the relative error context (because a \$50k error on a \$100k home is more significant than a \$50k error on a \$10M home).

## Training Routine  
**Instruction:** Describe the training routine in detail: which optimiser(s) are used, maximum epochs, early-stopping criterion, and the plot you will monitor (including axes, legend).  
**Running example:**  
- Optimisers: ADAM is used for the deep model; optionally we run SGD for comparative experiments.  
- Maximum epochs: 100  
- Early-stopping criterion: Training stops if validation MSE does not improve for 10 consecutive epochs.  
- Plot specification:  
  - X-axis: Epoch  
  - Y-axis: Loss (MSE)  
  - Curves: “Train Loss” and “Validation Loss”  
  - Legend entries: “Train”, “Val”  

Through this specification we ensure training proceeds in a well-defined manner and that we can visually confirm convergence behaviour.

## Evaluation Metrics  
**Instruction:** Define the evaluation metrics and associated visualisations *before* running the experiment. For regression tasks define the plots with axes, legends etc.; if a classifier conversion is used, define confusion matrix etc.  
**Running example:**  
**Metrics:**  
- MSE (Mean Squared Error)  
- MAE (Mean Absolute Error)  
- MAPE (Mean Absolute Percentage Error)  
- Additional classification scenario: Define houses priced under \$300,000 as “low-price” class; compute confusion matrix, precision, recall, F1 score.

**Pre‐specified plots:**  
1. **Scatter plot of actual vs. predicted price**  
   - X-axis: Actual price (USD)  
   - Y-axis: Predicted price (USD)  
   - Plot: Points = model predictions  
   - Overlay: Diagonal line `y = x` as reference  
   - Legend: “Predictions”  
2. **Histogram of residuals (predicted minus actual)**  
   - X-axis: Residual value (USD)  
   - Y-axis: Count of examples  
   - Legend: “Residuals”  
3. **Confusion matrix heatmap for classification threshold**  
   - Axes: True label (rows) vs Predicted label (columns)  
   - Color scale: count of cases per cell  
   - Annotation: cell counts and maybe percentages  
   - Legend: “Counts”  

By pre-defining these, we commit to both numerical metrics and visual inspections to answer the core question: _Did the model work?_

## Hypothesis  
**Instruction:** Prior to experimentation articulate a testable hypothesis. State what you expect comes out of your model comparison, and pre-specify a plot that will illustrate the hypothesis.  
**Running example:**  
**Hypothesis:** Incorporating multi-modal embeddings (image + text) into the regression model will reduce MSE by at least 15% relative to the tabular-only baseline.  
**Plot specification:**  
- X-axis: Model variant (Baseline, Deep Model)  
- Y-axis: MSE (normalized or USD)  
- Bars or points with error bars representing standard deviation over multiple runs  
- Legend: “Model variant”  

This sets a clear success criterion and visualization plan before execution.

## Conclusion & Next Steps  
**Instruction:** Conclude by summarising how the experiment specification is complete and by outlining the next step depending on outcome.  
**Running example:**  
We have specified every component of the machine-learning experiment — inputs, outputs, problem framing (supervised), ground-truth labels, data splits, model architectures (baseline and DNN), loss function, training routine, evaluation metrics and visualisations, and hypothesis. Once we run the experiment and obtain results, if the hypothesis is satisfied (≥ 15% MSE reduction), the next step is to fine-tune the image/text encoder layers jointly and perhaps explore additional modalities (e.g., neighbourhood map embeddings). If the hypothesis is not met, we will conduct an ablation study: tabular only vs tabular+image vs tabular+text to identify which modalities contribute and whether data quality or training routine require adjustment.

Thank you for reading. If you apply this structured specification template to your own ML experiments—replacing the running example variables with your domain data—you will arrive at clarity, reproducibility, and purpose-driven experimentation.

### Optional: Code Snippet or Template  
```python
# Example: Data split
train_df, val_df, test_df = stratified_split(df,
                                              stratify=['urban_rural','price_quantile'],
                                              sizes=[0.70,0.15,0.15],
                                              seed=42)

# Example: Model training
model = MultiModalModel(tabular_dim=..., embed_dim_image=128, embed_dim_text=128)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
criterion = nn.MSELoss()
early_stop = EarlyStopping(patience=10, monitor='val_mse')

for epoch in range(1, 101):
    train_loss = train_one_epoch(model, train_loader, optimizer, criterion)
    val_loss = evaluate(model, val_loader, criterion)
    record_losses(epoch, train_loss, val_loss)
    if early_stop.step(val_loss):
        break

# Example: Pre-specified plot (pseudo-code)
plt.plot(epochs, train_losses, label='Train Loss')
plt.plot(epochs, val_losses, label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss (MSE)')
plt.legend()
plt.show()
