"""Enhanced criteria matching to complement embedding-based ranking.

This module extracts key criteria from resumes and jobs, then provides
additional scoring factors (skill match, experience level, etc.) that can
be combined with embedding similarity.
"""
from __future__ import annotations

import re
from typing import Dict, List, Set, Tuple
import numpy as np


# Common technical skills by category
SKILL_CATEGORIES = {
    "languages": {
        "python", "java", "javascript", "typescript", "c++", "c#", "ruby", "go",
        "rust", "kotlin", "scala", "php", "swift", "objective-c", "dart", "r"
    },
    "web": {
        "react", "angular", "vue", "node", "express", "django", "flask", "spring",
        "asp.net", "fastapi", "rails", "laravel"
    },
    "database": {
        "sql", "postgres", "postgresql", "mysql", "mongodb", "redis", "cassandra",
        "elasticsearch", "dynamodb", "oracle"
    },
    "cloud": {
        "aws", "azure", "gcp", "google cloud", "heroku", "docker", "kubernetes",
        "openshift"
    },
    "devops": {
        "docker", "kubernetes", "jenkins", "gitlab", "github", "circleci",
        "terraform", "ansible", "devops"
    },
    "data": {
        "spark", "hadoop", "pandas", "numpy", "scipy", "scikit-learn", "tensorflow",
        "pytorch", "keras", "ml", "machine learning", "data science", "analytics"
    },
    "soft_skills": {
        "problem-solving", "collaboration", "teamwork", "communication", "leadership",
        "mentoring", "adaptability", "time management"
    }
}

# Flatten for quick lookup
ALL_SKILLS = set()
for category in SKILL_CATEGORIES.values():
    ALL_SKILLS.update(category)


def extract_years_of_experience(text: str) -> float:
    """Try to extract total years of experience from resume text."""
    text_lower = text.lower()
    
    # Look for patterns like "5+ years", "5 years experience", etc.
    patterns = [
        r"(\d+)\+?\s*years?\s+(?:of\s+)?experience",
        r"experience[:\s]+(\d+)\s*years?",
        r"(\d+)\s+years?\s+(?:of\s+)?(?:software|developer|engineer)"
    ]
    
    matches = []
    for pattern in patterns:
        found = re.findall(pattern, text_lower)
        if found:
            # Filter out empty strings and convert to int
            matches.extend([int(m) for m in found if m])
    
    if matches:
        return float(max(matches))
    
    # Fallback: count job entries as proxy (rough estimate)
    job_keywords = ["engineer", "developer", "manager", "lead"]
    job_count = sum(1 for kw in job_keywords if text_lower.count(kw))
    return max(1.0, float(job_count) * 1.5)


def extract_education_level(text: str) -> str:
    """Extract highest education level from resume."""
    text_lower = text.lower()
    
    if re.search(r"ph\.?d|doctorate", text_lower):
        return "phd"
    if re.search(r"master", text_lower):
        return "masters"
    if re.search(r"bachelor", text_lower):
        return "bachelor"
    if re.search(r"associate|diploma", text_lower):
        return "associate"
    
    return "unknown"


def extract_skills(text: str) -> Dict[str, Set[str]]:
    """Extract skills from text, organized by category."""
    text_lower = text.lower()
    found_skills = {}
    
    for category, skills in SKILL_CATEGORIES.items():
        found = set()
        for skill in skills:
            # Use word boundaries for accurate matching
            pattern = r"\b" + re.escape(skill) + r"\b"
            if re.search(pattern, text_lower):
                found.add(skill)
        if found:
            found_skills[category] = found
    
    return found_skills


def extract_location(text: str) -> str:
    """Try to extract location from resume (city, country, region)."""
    text_lower = text.lower()
    
    # Common location patterns
    location_patterns = [
        r"(?:based|located|location)[:\s]+([a-z\s]+?)(?:,|$|\n)",
        r"(?:^|\n)([a-z\s]+?)\s*(?:,\s*[a-z]{2}|\s*[a-z]{3,}|$)"
    ]
    
    for pattern in location_patterns:
        match = re.search(pattern, text_lower)
        if match:
            location = match.group(1).strip()
            if len(location.split()) <= 3:  # Reasonable location string
                return location
    
    return "unknown"


class CriteriaMatcher:
    """Combines embedding similarity with criteria-based matching."""
    
    def __init__(self):
        self.job_criteria = {}
        self.candidate_criteria = {}
    
    def analyze_job(self, job_id: str, job_text: str) -> Dict:
        """Extract requirements from job description."""
        skills = extract_skills(job_text)
        years_required = self._extract_years_requirement(job_text)
        education = self._extract_education_requirement(job_text)
        location = extract_location(job_text)
        
        criteria = {
            "job_id": job_id,
            "skills": skills,
            "years_required": years_required,
            "education": education,
            "location": location,
        }
        
        self.job_criteria[job_id] = criteria
        return criteria
    
    def analyze_candidate(self, candidate_id: str, resume_text: str) -> Dict:
        """Extract profile from resume."""
        skills = extract_skills(resume_text)
        years = extract_years_of_experience(resume_text)
        education = extract_education_level(resume_text)
        location = extract_location(resume_text)
        
        criteria = {
            "candidate_id": candidate_id,
            "skills": skills,
            "years_of_experience": years,
            "education": education,
            "location": location,
        }
        
        self.candidate_criteria[candidate_id] = criteria
        return criteria
    
    def score_match(self, job_id: str, candidate_id: str, embedding_similarity: float = 0.5) -> float:
        """Score a job-candidate match combining multiple criteria.
        
        Args:
            job_id: Job identifier
            candidate_id: Candidate identifier
            embedding_similarity: Base similarity score from embeddings [0, 1]
            
        Returns:
            Combined score [0, 1]
        """
        if job_id not in self.job_criteria or candidate_id not in self.candidate_criteria:
            return embedding_similarity
        
        job = self.job_criteria[job_id]
        cand = self.candidate_criteria[candidate_id]
        
        # Skills match (40% weight)
        skill_score = self._compute_skill_match(job["skills"], cand["skills"])
        
        # Experience level match (25% weight)
        exp_score = self._compute_experience_match(
            job.get("years_required", 0),
            cand.get("years_of_experience", 0)
        )
        
        # Education match (15% weight)
        edu_score = self._compute_education_match(
            job.get("education"),
            cand.get("education")
        )
        
        # Location match (10% weight)
        loc_score = self._compute_location_match(
            job.get("location"),
            cand.get("location")
        )
        
        # Embedding similarity (10% weight as baseline)
        emb_score = embedding_similarity
        
        # Weighted combination
        combined = (
            0.40 * skill_score +
            0.25 * exp_score +
            0.15 * edu_score +
            0.10 * loc_score +
            0.10 * emb_score
        )
        
        return float(np.clip(combined, 0, 1))
    
    def _compute_skill_match(self, job_skills: Dict[str, Set[str]], 
                            cand_skills: Dict[str, Set[str]]) -> float:
        """Score skill overlap. Prefers category matches."""
        if not job_skills:
            return 0.5  # Neutral if no skills specified
        
        total_job_skills = sum(len(s) for s in job_skills.values())
        if total_job_skills == 0:
            return 0.5
        
        # Count exact matches
        matched = 0
        for category, skills in job_skills.items():
            cand_category = cand_skills.get(category, set())
            matched += len(skills & cand_category)  # intersection
        
        # Partial match: has some skills (0.3x weight)
        unmatched = total_job_skills - matched
        partial_match = sum(1 for cat_skills in cand_skills.values() for s in cat_skills)
        partial_bonus = min(0.2, partial_match * 0.05)
        
        score = (matched / total_job_skills) * 0.8 + partial_bonus
        return float(np.clip(score, 0, 1))
    
    def _compute_experience_match(self, years_required: float, years_available: float) -> float:
        """Score experience level. Prefer overqualification over underqualification."""
        if years_required <= 0:
            return 0.5  # Neutral if not specified
        
        ratio = years_available / years_required
        
        # Underqualified: harsh penalty
        if ratio < 0.7:
            return 0.2 * ratio
        
        # Well-qualified: bonus (up to 1.0)
        if ratio >= 1.0:
            return min(1.0, 0.7 + 0.3 * min(1.0, (ratio - 1.0) / 2.0))
        
        # Slightly underqualified but close
        return 0.5 + 0.5 * ratio
    
    def _compute_education_match(self, job_edu: str, cand_edu: str) -> float:
        """Score education level match."""
        edu_levels = ["unknown", "associate", "bachelor", "masters", "phd"]
        
        job_idx = edu_levels.index(job_edu) if job_edu in edu_levels else 0
        cand_idx = edu_levels.index(cand_edu) if cand_edu in edu_levels else 0
        
        if job_idx == 0:
            return 0.5  # No requirement specified
        
        # Exact match or overqualified is good
        if cand_idx >= job_idx:
            return 1.0
        
        # Underqualified: penalty proportional to difference
        gap = job_idx - cand_idx
        return max(0.3, 1.0 - (gap * 0.2))
    
    def _compute_location_match(self, job_loc: str, cand_loc: str) -> float:
        """Score location match (simple string similarity)."""
        if job_loc == "unknown" or cand_loc == "unknown":
            return 0.5  # Can't determine, neutral
        
        if job_loc.lower() == cand_loc.lower():
            return 1.0  # Exact match
        
        # Partial match (e.g., same country, different city)
        job_parts = set(job_loc.lower().split())
        cand_parts = set(cand_loc.lower().split())
        
        if job_parts & cand_parts:
            return 0.7  # Some location overlap
        
        return 0.3  # Different locations
    
    def _extract_years_requirement(self, job_text: str) -> float:
        """Extract years required from job description."""
        text_lower = job_text.lower()
        
        patterns = [
            r"(\d+)\+?\s*years?\s+(?:of\s+)?(?:experience|expertise)",
            r"require[sd]?[:\s]+(\d+)\s+years?",
            r"(\d+)\s+years?\s+(?:minimum|min|required|req)"
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text_lower)
            if match:
                return float(match.group(1))
        
        return 0.0  # Not specified
    
    def _extract_education_requirement(self, job_text: str) -> str:
        """Extract education requirement from job description."""
        text_lower = job_text.lower()
        
        if re.search(r"(?:require|must have).*(?:ph\.?d|doctorate)", text_lower):
            return "phd"
        if re.search(r"(?:require|must have).*master", text_lower):
            return "masters"
        if re.search(r"(?:require|must have).*bachelor", text_lower):
            return "bachelor"
        if re.search(r"(?:require|prefer).*high school|diploma", text_lower):
            return "associate"
        
        return "unknown"
