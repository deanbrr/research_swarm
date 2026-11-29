"""Seasonal naive: the forecast for a day is the demand observed on the same weekday one week earlier."""


def predict(history, future):
    return history["demand"][:, -7:]
