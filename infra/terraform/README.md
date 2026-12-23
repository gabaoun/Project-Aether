# Infrastructure as Code (Terraform)

1. **ECS Fargate** runs the FastAPI app (this repo's own `Dockerfile`) as an
   always-on service inside a dedicated VPC with two public subnets.
2. **Lambda + API Gateway (HTTP API)** processes a document already in S3 on
   demand (`src/infra/aws/api_trigger_handler.py`), next to the S3-triggered
   Lambda in the AWS SAM template (`../../template.yaml`). The route requires
   IAM authorization.

This is a **demonstration IaC module**, not a drop-in production deploy - see
the caveats in `main.tf`'s comments, in particular:

- No ALB in front of the ECS service - the task gets a public IP directly for
  simplicity. Add an Application Load Balancer + target group before using
  this for anything beyond a demo/interview walkthrough.
- Never run against a real AWS account with `terraform apply` blindly - review
  the plan output first (`terraform plan`), same as any infrastructure change.

## Usage

```bash
terraform init
terraform validate
terraform plan -var="container_image=<your-ecr-repo>:<tag>" -var="documents_bucket=<bucket>"
```

`container_image` and `documents_bucket` have no default - build and
push the image first:

```bash
docker build -t <your-ecr-repo>:<tag> ..
docker push <your-ecr-repo>:<tag>
```
