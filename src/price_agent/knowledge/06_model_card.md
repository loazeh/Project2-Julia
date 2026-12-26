# About the price model

The price tier model is a logistic regression trained on 2000 phones with 20 hardware specifications. Its validation
accuracy is 97.5%. RAM is by far the most important specification, followed by battery capacity and screen resolution.
The model does not know the brand, the age or the condition of a phone. It was trained on phones with at most
4 GB of RAM, so its answer for newer phones is less reliable.
