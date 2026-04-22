from __future__ import annotations

import io
from datetime import timedelta

from minio import Minio
from minio.error import S3Error

from config.settings import settings
from src.domain.interfaces.services.i_file_storage_service import IFileStorageService
from src.infrastructure.observability.app_logger import logger


class MinioStorageService(IFileStorageService):

    def __init__(self) -> None:
        self.client = Minio(
            settings.MINIO_ENDPOINT,
            access_key=settings.MINIO_ACCESS_KEY,
            secret_key=settings.MINIO_SECRET_KEY,
            secure=settings.MINIO_USE_SSL,
        )
        self.bucket_name = settings.MINIO_BUCKET_NAME
        self._ensure_bucket()

    def _ensure_bucket(self) -> None:
        try:
            if not self.client.bucket_exists(self.bucket_name):
                self.client.make_bucket(self.bucket_name)
            logger.info(f"MinIO bucket ready: {self.bucket_name}")
        except S3Error as exc:
            logger.error(f"S3Error in _ensure_bucket: {exc}")
            raise

    def upload(self, file_bytes: bytes, filename: str) -> str:
        key = f"{settings.MINIO_UPLOAD_PREFIX}/{filename}"
        try:
            self.client.put_object(
                self.bucket_name,
                key,
                io.BytesIO(file_bytes),
                length=len(file_bytes),
                content_type="application/octet-stream",
            )
            logger.info(f"Uploaded to MinIO: {key} ({len(file_bytes)} bytes)")
            return key
        except S3Error as exc:
            logger.error(f"S3Error in upload: {exc}")
            raise

    def download(self, key: str) -> bytes:
        try:
            response = self.client.get_object(self.bucket_name, key)
            data = response.read()
            response.close()
            response.release_conn()
            logger.debug(f"Downloaded from MinIO: {key}")
            return data
        except S3Error as exc:
            logger.error(f"S3Error in download: {exc}")
            raise

    def delete(self, key: str) -> None:
        try:
            self.client.remove_object(self.bucket_name, key)
            logger.info(f"Deleted from MinIO: {key}")
        except S3Error as exc:
            logger.error(f"S3Error in delete: {exc}")
            raise

    def list_files(self) -> list[str]:
        try:
            objects = self.client.list_objects(
                self.bucket_name, prefix=f"{settings.MINIO_UPLOAD_PREFIX}/", recursive=True
            )
            return [obj.object_name for obj in objects]
        except S3Error as exc:
            logger.error(f"S3Error in list_files: {exc}")
            raise

    def get_presigned_url(self, key: str, expires: int = 3600) -> str:
        try:
            url = self.client.presigned_get_object(
                self.bucket_name,
                key,
                expires=timedelta(seconds=expires),
            )
            logger.debug(f"Presigned URL generated for: {key}")
            return url
        except S3Error as exc:
            logger.error(f"S3Error in get_presigned_url: {exc}")
            raise
