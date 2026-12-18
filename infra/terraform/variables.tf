variable "project_id" {
  description = "Target Google Cloud project ID for provisioning the synthetic Data & AI Skills Coach."
  type        = string
}

variable "region" {
  description = "Primary Google Cloud region for Vertex AI Agent Engine, Artifact Registry, and Cloud Run."
  type        = string
  default     = "us-central1"
}

variable "environment" {
  description = "Deployment environment label (dev, staging, prod)."
  type        = string
  default     = "dev"
}

variable "agent_service_account_id" {
  description = "Short account ID for the least-privilege agent runtime service account."
  type        = string
  default     = "data-ai-skills-coach-sa"
}

variable "gemini_api_key_secret_id" {
  description = "Secret Manager secret ID storing the Gemini API key when not using Vertex AI ADC."
  type        = string
  default     = "gemini-api-key"
}
