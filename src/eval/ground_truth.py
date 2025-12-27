"""Generate and manage ground truth labels for fairness evaluation."""
from __future__ import annotations

import csv
import re
import os
from typing import List, Dict, Tuple
from pathlib import Path


def extract_experience_years(resume_text: str) -> int:
    """Extract years of experience from resume text using regex."""
    patterns = [
        r'(\d+)\s*\+?\s*years?\s+of\s+experience',
        r'(\d+)\s*year',
    ]
    for pattern in patterns:
        match = re.search(pattern, resume_text.lower())
        if match:
            try:
                return int(match.group(1))
            except (ValueError, IndexError):
                continue
    return 0


def extract_skills_from_text(text: str, skill_keywords: List[str]) -> set:
    """Extract skill mentions from resume text."""
    text_lower = text.lower()
    found_skills = set()
    for skill in skill_keywords:
        if skill.lower() in text_lower:
            found_skills.add(skill.lower())
    return found_skills


def create_synthetic_ground_truth(resumes: List[Dict], jobs: List[Dict]) -> List[Dict]:
    """
    Generate synthetic ground truth labels based on skill overlap and experience.
    
    Scoring:
    - Skill match: % of required skills found in resume (40% weight)
    - Experience match: whether candidate has minimum years (30% weight)
    - Education match: whether candidate has required education (20% weight)
    - Nice-to-have bonus: extra points for nice-to-have skills (10% weight)
    """
    all_skills = set()
    for job in jobs:
        all_skills.update(job.get("required_skills", []))
        all_skills.update(job.get("nice_to_have_skills", []))
    
    skill_list = list(all_skills)
    ground_truth = []
    
    for job in jobs:
        required_skills = set(s.lower() for s in job.get("required_skills", []))
        nice_skills = set(s.lower() for s in job.get("nice_to_have_skills", []))
        min_experience = job.get("min_experience_years", 0) or 0
        required_education = (job.get("education_level") or "").lower()
        
        for resume in resumes:
            text = resume.get("text", "").lower()
            
            # Skill matching
            resume_skills = extract_skills_from_text(text, skill_list)
            
            if required_skills:
                required_match = len(required_skills & resume_skills) / len(required_skills)
            else:
                required_match = 0.8  # If no required skills specified, give benefit of doubt
            
            if nice_skills:
                nice_match = len(nice_skills & resume_skills) / len(nice_skills)
            else:
                nice_match = 0.0
            
            # Experience matching
            years = extract_experience_years(text)
            experience_match = 1.0 if years >= min_experience else min(years / max(min_experience, 1), 0.5)
            
            # Education matching (simple keyword check)
            education_match = 0.0
            if required_education in ["bachelor", "bs", "undergraduate"]:
                if any(x in text for x in ["bachelor", "b.s", "undergraduate", "degree"]):
                    education_match = 1.0
            elif required_education in ["master", "ms", "graduate"]:
                if any(x in text for x in ["master", "m.s", "graduate"]):
                    education_match = 1.0
            else:
                education_match = 0.5  # Neutral if no education requirement
            
            # Combine scores
            score = (
                0.40 * required_match +
                0.10 * nice_match +
                0.30 * experience_match +
                0.20 * education_match
            )
            
            # Binary label: 1 if >= 0.5, else 0
            label = 1 if score >= 0.5 else 0
            
            ground_truth.append({
                "resume_id": resume.get("id"),
                "job_id": job.get("id"),
                "label": label,
                "match_score": round(score, 3),
                "skill_match": round(required_match, 3),
                "experience_match": round(experience_match, 3),
                "education_match": round(education_match, 3),
            })
    
    return ground_truth


def save_ground_truth(ground_truth: List[Dict], output_path: str) -> None:
    """Save ground truth labels to CSV."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    fieldnames = [
        "resume_id", "job_id", "label", "match_score",
        "skill_match", "experience_match", "education_match"
    ]
    
    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(ground_truth)
    
    print(f"Ground truth saved to {output_path}")


def load_ground_truth(path: str) -> Dict[Tuple[str, str], int]:
    """Load ground truth labels from CSV.
    
    Returns dict: (resume_id, job_id) -> label
    """
    labels = {}
    if not os.path.exists(path):
        return labels
    
    with open(path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (row["resume_id"], row["job_id"])
            labels[key] = int(row["label"])
    
    return labels


def get_ground_truth_for_job(ground_truth_labels: Dict[Tuple[str, str], int], 
                             job_id: str, resume_ids: List[str]) -> List[int]:
    """Get binary labels for a specific job and list of resume IDs."""
    labels = []
    for rid in resume_ids:
        label = ground_truth_labels.get((rid, job_id), 0)
        labels.append(label)
    return labels
