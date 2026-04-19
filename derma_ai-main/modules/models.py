"""DERMAI — SQLAlchemy models (SQLite / PostgreSQL)"""

from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
import json

db = SQLAlchemy()


class User(db.Model):
    __tablename__ = 'users'
    id            = db.Column(db.Integer, primary_key=True)
    name          = db.Column(db.String(120), nullable=False)
    email         = db.Column(db.String(200), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)
    created_at    = db.Column(db.DateTime, default=datetime.utcnow)
    analyses      = db.relationship('SkinAnalysis', backref='user', lazy=True,
                                    cascade='all, delete-orphan')
    products      = db.relationship('ProductResult', backref='user', lazy=True,
                                    cascade='all, delete-orphan')

    def to_dict(self):
        return {'id': self.id, 'name': self.name, 'email': self.email}


class SkinAnalysis(db.Model):
    __tablename__  = 'skin_analyses'
    id             = db.Column(db.Integer, primary_key=True)
    user_id        = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=True)
    skin_type      = db.Column(db.String(50))
    has_acne       = db.Column(db.Boolean, default=False)
    acne_severity  = db.Column(db.String(30))
    conditions     = db.Column(db.Text)
    scores         = db.Column(db.Text)
    confidence     = db.Column(db.Text)
    model_used     = db.Column(db.Boolean, default=False)
    created_at     = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self):
        return {
            'id':            self.id,
            'skin_type':     self.skin_type,
            'has_acne':      self.has_acne,
            'acne_severity': self.acne_severity,
            'conditions':    json.loads(self.conditions  or '[]'),
            'scores':        json.loads(self.scores      or '{}'),
            'confidence':    json.loads(self.confidence  or '{}'),
            'model_used':    self.model_used,
            'date':          self.created_at.strftime('%d %b %Y'),
        }


class ProductResult(db.Model):
    __tablename__    = 'product_results'
    id               = db.Column(db.Integer, primary_key=True)
    user_id          = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=True)
    product_name     = db.Column(db.String(200))
    ingredients_raw  = db.Column(db.Text)
    score            = db.Column(db.Float)
    verdict          = db.Column(db.String(60))
    breakdown        = db.Column(db.Text)
    created_at       = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self):
        return {
            'id':           self.id,
            'product_name': self.product_name,
            'score':        self.score,
            'verdict':      self.verdict,
            'breakdown':    json.loads(self.breakdown or '{}'),
            'date':         self.created_at.strftime('%d %b %Y'),
        }
