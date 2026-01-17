from sqlalchemy import Column, Integer, String, Float, DateTime
from sqlalchemy.sql import func
from app.db.session import Base

class Prediction(Base):
    """Modelo para guardar predicciones"""
    __tablename__ = "predictions"
    
    id = Column(Integer, primary_key=True, index=True)
    features = Column(String, nullable=False)  # JSON string
    prediction = Column(Integer, nullable=False)
    confidence = Column(Float, nullable=True)
    model_version = Column(String, default="v1")
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    def __repr__(self):
        return f"<Prediction(id={self.id}, prediction={self.prediction}, confidence={self.confidence})>"

class IrisClassification(Base):
    """Modelo específico para clasificación de Iris"""
    __tablename__ = "iris_classifications"
    
    id = Column(Integer, primary_key=True, index=True)
    sepal_length = Column(Float, nullable=False)
    sepal_width = Column(Float, nullable=False)
    petal_length = Column(Float, nullable=False)
    petal_width = Column(Float, nullable=False)
    predicted_class = Column(Integer, nullable=False)  # 0: Setosa, 1: Versicolor, 2: Virginica
    confidence = Column(Float, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    def __repr__(self):
        class_names = {0: "Setosa", 1: "Versicolor", 2: "Virginica"}
        return f"<IrisClassification(id={self.id}, class={class_names.get(self.predicted_class)})>"
