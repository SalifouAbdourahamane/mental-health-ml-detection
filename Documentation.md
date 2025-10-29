## **Project Documentation: GO DATA SCIENCE 4.0 - Mental Health Text Classification**
### By : Abdourahamane Ide Salifou , Engineering Student in AI at Carnegie Mellon University Africa
---

## **1. Project Overview**

### **Challenge**
Mental health awareness has become increasingly critical in the digital age, with individuals often expressing their struggles through online platforms. Early detection of mental health issues from text-based content can enable timely interventions, potentially saving lives. This project aims to classify text entries from online discussions into five mental health categories:  
- **Anxiety**  
- **Depression**  
- **PTSD and Trauma**  
- **Relationship and Family Issues**  
- **Suicidal Thoughts and Self-Harm**  

The dataset includes titles, content, and labeled targets (categories). The goal is to build a model with **high accuracy** to classify unseen text into the correct category, supporting mental health professionals and automated support systems.

---

## **2. Solution Overview**

### **Approach**
The solution leverages **RoBERTa (Robustly Optimized BERT Approach)**, a state-of-the-art transformer-based model, fine-tuned for sequence classification. Key steps include:  
1. **Text Preprocessing**: Combine titles and content, clean text, and handle missing values.  
2. **Class Imbalance Handling**: Visualize class distribution and adjust training strategies.  
3. **Model Architecture**: Use RoBERTa for contextual understanding of mental health-related text.  
4. **Training**: Optimize hyperparameters for accuracy on imbalanced data.  

### **Why RoBERTa?**
- **Strengths**:  
  - Pre-trained on a massive corpus, capturing nuanced language patterns.  
  - Superior performance on text classification tasks compared to BERT and XLNet.  
  - Handles long sequences (up to 512 tokens) effectively.  
- **Suitability**:  
  - Mental health discussions often involve complex, context-dependent language.  
  - RoBERTa’s attention mechanism captures subtle emotional cues and thematic keywords.  

---

## **3. Architecture**

### **Pipeline**
1. **Data Preparation**:  
   - **Input**: Raw text (title + content).  
   - **Preprocessing**:  
     - Combine `title` and `content` into a single text field.  
     - Handle missing values with `fillna()`.  
   - **Class Encoding**: Convert categorical labels (e.g., "depression") to numeric IDs.  

2. **Tokenization**:  
   - Use `RobertaTokenizer` to tokenize text into input IDs and attention masks.  
   - **Max Sequence Length**: 512 tokens (optimized for GPU memory and context retention).  

3. **Model Architecture**:  
   - **Base Model**: `RobertaForSequenceClassification` (pre-trained on English text).  
   - **Classification Head**: A dense layer with `num_classes=5`.  
   - **Training Configuration**:  
     - **Learning Rate**: 2e-5 (prevents overfitting while enabling fine-tuning).  
     - **Batch Size**: 32 (balanced memory usage and gradient stability).  
     - **Epochs**: 3 (early stopping prevents overfitting).  

4. **Training**:  
   - **Hardware**: Google Colab T4 GPU (16GB VRAM).  
   - **Training Time**: 1 hour 42 minutes.  
   - **Inference Time**: 3 minutes (for test data).  

---

## **4. Model Performance**

### **Validation Metrics**
- **Accuracy**: **79.85%**  
- **Classification Report**:  
  | Class | Precision | Recall | F1-Score | Support |  
  |-------|-----------|--------|----------|---------|  
  | 0 (Anxiety) | 0.87 | 0.85 | 0.86 | 1326 |  
  | 1 (Depression) | 0.71 | 0.78 | 0.74 | 1126 |  
  | 2 (PTSD) | 0.76 | 0.73 | 0.74 | 368 |  
  | 3 (Relationships) | 0.82 | 0.83 | 0.83 | 1364 |  
  | 4 (Suicidal) | 0.74 | 0.52 | 0.61 | 247 |  

- **Key Observations**:  
  - **Class 4 (Suicidal Thoughts)** has the lowest recall (52%), likely due to class imbalance (only 1,156 samples).  
  - **Class 0 (Anxiety)** performs best, reflecting its larger representation in the dataset.  

### **Test Data Performance**
- **Accuracy**: **78.84%** (slight drop from validation, indicating minor overfitting).  

---

## **5. Data Insights**

### **Class Distribution**
| Category | Count |  
|----------------------------|-------|  
| Anxiety | 6,652 |  
| Depression | 5,836 |  
| PTSD and Trauma | 1,819 |  
| Relationship Issues | 6,688 |  
| Suicidal Thoughts | 1,156 |  

- **Imbalance**: Suicidal thoughts are underrepresented (10% of the largest class).  

### **Text Analysis**
- **Word Clouds**:  
  - **Anxiety**: Frequent terms like "panic," "stress," "overwhelmed."  
  - **Suicidal Thoughts**: Terms like "end," "pain," "hopelessness."  
- **Contextual Nuances**:  
  - Relationship issues often include phrases like "communication breakdown," "family conflict."  
  - PTSD discussions mention "flashbacks," "trauma," "nightmares."  

---

## **6. Recommendations for Improvement**

### **Class Imbalance**  
1. **Oversampling**: Use SMOTE or duplicate minority-class samples.  
2. **Loss Function**: Replace cross-entropy with **Focal Loss** to penalize misclassified minority classes.  
3. **Weighted Sampling**: Assign higher weights to underrepresented classes during training.  

### **Model Enhancements**  
1. **Data Augmentation**:  
   - **Back-Translation**: Generate synthetic text (e.g., translate to French and back to English).  
   - **Synonym Replacement**: Replace words with synonyms (e.g., "sad" → "depressed").  
2. **Larger Models**: Try **RoBERTa-large** (more parameters, higher accuracy).  
3. **Hyperparameter Tuning**:  
   - Adjust learning rate (1e-5 to 3e-5).  
   - Increase epochs (4–5) with early stopping.  
4. **Ensemble Methods**: Combine predictions from RoBERTa, XLNet, and GPT-2.  

### **Deployment**  
- **Quantization**: Optimize model size for faster inference using `torch.quantization`.  
- **Ethical Safeguards**: Add a rule-based layer to flag high-risk predictions (e.g., suicidal thoughts) for human review.  

---

## **7. Training Environment**
- **Platform**: Google Colab (T4 GPU, 16GB VRAM).  
- **Libraries**:  
  - `transformers==4.48.3`, `scikit-learn==1.6.1`, `pandas==2.2.2` ,`numpy==1.26.4`.  
- **Training Time**: 1h 42m (3 epochs).  
- **Inference Time**: 2m (test data).  

---

## **8. Conclusion**

This project demonstrates the effectiveness of transformer-based models like RoBERTa in classifying mental health-related text with **~79% accuracy**. Key takeaways:  
- **Strengths**: RoBERTa captures nuanced language patterns in mental health discussions.  
- **Limitations**: Class imbalance reduces performance on rare categories (e.g., suicidal thoughts).  
- **Impact**: A production-ready version could assist mental health platforms in triaging support requests and prioritizing high-risk cases.  

### **Next Steps**  
1. Implement class-balancing techniques.  
2. Deploy the model as an API for real-time predictions.  
3. Collaborate with mental health professionals to validate predictions.  

**Final Submission File**: `submission_roberta.csv`.  

--- 
