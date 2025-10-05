// Optional CSV upload progress
const uploadForm = document.querySelector('form');
if (uploadForm) {
    uploadForm.addEventListener('submit', () => {
        alert("Uploading CSV file...");
    });
}
