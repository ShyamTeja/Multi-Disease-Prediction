import unittest
from unittest.mock import patch
from werkzeug.datastructures import MultiDict
from app import app, parse_features, SCHEMAS

class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_feature_order(self):
        fields = SCHEMAS["diabetes"]
        form = MultiDict([(field, str(i)) for i, field in reversed(list(enumerate(fields)))])
        name, values = parse_features(form)
        self.assertEqual(name, "diabetes")
        self.assertEqual(values.tolist(), [list(range(len(fields)))])

    def test_invalid_fields(self):
        self.assertEqual(self.client.post("/predict", data={"age": "abc"}).status_code, 400)

    def test_nonfinite(self):
        form = MultiDict([(field, "nan") for field in SCHEMAS["diabetes"]])
        with self.assertRaises(ValueError):
            parse_features(form)

    def test_missing_image(self):
        self.assertEqual(self.client.post("/malariapredict").status_code, 400)

    def test_get_prediction_not_allowed(self):
        self.assertEqual(self.client.get("/predict").status_code, 405)

    @patch("app.get_model")
    def test_prediction(self, get_model):
        get_model.return_value.predict.return_value = [1]
        response = self.client.post("/predict", data={field: "1" for field in SCHEMAS["diabetes"]})
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Experimental model output", response.data)

if __name__ == "__main__":
    unittest.main()
