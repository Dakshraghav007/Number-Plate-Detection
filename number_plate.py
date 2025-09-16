import cv2 
haarcascade = r"C:\Users\Acer\OneDrive\Desktop\mynuberplatesystem\numberbplate project\model\haarcascade_russian_plate_number.xml"

cap = cv2.VideoCapture(0)  # webcam

cap.set(3, 640) #set width
cap.set(4, 480) #set height


min_area = 500 #min area for a detected region to be considered as a License plate"
count = 0

while True: #infinite loop
    success, img = cap.read() # reading frames from webcam


    # creating a license plate classifier
    plate_cascade = cv2.CascadeClassifier(haarcascade)

    # coverting the frames to gray scale for easy processing
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    plates = plate_cascade.detectMultiScale(img_gray, 1.1, 4)  # scale factor min no neighbour

    # iterating through  the detected plates
    for(x, y, w, h) in plates:
        area = w * h
        # if area is greater than the min area , draw a rectangle around 
        # the plate text "License Plate" on the top left corner of the rectangle.
        # also display the region of interest(ROI) if the plate
        if area > min_area:
            cv2.rectangle(img, (x, y), (x+w, y+h), (0,255, 0), 2)
            # display the text "License plate " on the top left corner of
            # the rectangle
            # also show the roi of plate
            cv2.putText(img, "License Plate", (x,y-5), cv2.FONT_HERSHEY_COMPLEX_SMALL,1 ,(255 ,0, 255), 2)
            # display the region of interest of the license plate.
            image_roi = img[y:y+h,x:x+w] 
            cv2.imshow("ROI", image_roi) # display roi in the separate window

    cv2.imshow("Result", img)
     # saving the key when 's' key is pressed
     # waitkey(1) means that the program will wait for 1 millisecond
     # and then check if the 's' key is pressed. If it is pressed, the
     # program will save the plate and display the text "Plate saved" 

    if cv2.waitKey(1) & 0xFF == ord('s'):
       cv2.imwrite("plate_"+ str(count) + ".jpg", image_roi)  
       cv2.rectangle(img, (0, 200), (640, 300), (0, 255, 0), cv2.FILLED)
       cv2.putText(img, "plate saved", (150, 265),cv2.FONT_HERSHEY_COMPLEX_SMALL,2,(0,0,255), 2)
       cv2.imshow("Results",img)      
       cv2.waitKey(500)
       count +=1


    